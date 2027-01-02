"""Directional AO integral derivatives for local MP2 Hessians."""
import numpy as np
from pyscf import df, lib

from ._second import Jet, einsum, solve


def _atoms(mol):
    return np.repeat(np.arange(mol.natm), np.diff(mol.aoslice_by_atom()[:, 2:], axis=1).ravel())


class Fit:
    """Three-center and Coulomb metric derivatives, including auxiliary motion."""

    def __init__(self, mol, aux):
        self.ao, self.aux = _atoms(mol), _atoms(aux)
        n, m = mol.nao, aux.nao
        self.b = df.incore.aux_e2(mol, aux, 'int3c2e')
        self.metric = aux.intor_symmetric('int2c2e')
        self.b1 = -df.incore.aux_e2(mol, aux, 'int3c2e_ip1', comp=3)
        self.b11, self.b12 = (df.incore.aux_e2(mol, aux, name, comp=9).reshape(3, 3, n, n, m)
                              for name in ('int3c2e_ipip1', 'int3c2e_ipvip1'))
        self.m1 = -aux.intor('int2c2e_ip1', comp=3)
        self.m11 = -aux.intor('int2c2e_ip1ip2', comp=9).reshape(3, 3, m, m)

    def along(self, direction):
        # Work relative to each auxiliary center. Simultaneous translation
        # of all three slots leaves the integral unchanged.
        v = direction[self.aux]
        a = direction[self.ao, None] - v
        db = np.einsum('ipx,xijp->ijp', a, self.b1)
        h = np.einsum('ipx,ipy,xyijp->ijp', a, a, self.b11)
        h += np.einsum('ipx,jpy,xyijp->ijp', a, a, self.b12)
        b = Jet(self.b, db+db.swapaxes(0, 1), h+h.swapaxes(0, 1))
        w = v[:, None]-v
        m = Jet(self.metric, np.einsum('ijx,xij->ij', w, self.m1),
                np.einsum('ijx,ijy,xyij->ij', w, w, self.m11))
        return b, m


class Exact:
    """Small-system reference. Store the three independent second derivative families."""

    def __init__(self, mol):
        self.ao = _atoms(mol)
        shape = (3, 3) + (mol.nao,)*4
        self.g1 = -mol.intor('int2e_ip1', comp=3, aosym='s1')
        self.g11, self.g12, self.g13 = (mol.intor('int2e_'+suffix, comp=9, aosym='s1').reshape(shape)
                                       for suffix in ('ipip1', 'ipvip1', 'ip1ip2'))

    def along(self, direction):
        v = direction[self.ao]

        def both(x):
            a = x+x.swapaxes(0, 1)
            return a+a.transpose(2, 3, 0, 1)

        dg = both(np.einsum('ix,xijkl->ijkl', v, self.g1))
        h = np.einsum('ix,iy,xyijkl->ijkl', v, v, self.g11)
        h += np.einsum('ix,jy,xyijkl->ijkl', v, v, self.g12)
        z = np.einsum('ix,ky,xyijkl->ijkl', v, v, self.g13)
        z = z + z.swapaxes(0, 1)
        return dg, both(h) + 2*(z + z.swapaxes(2, 3))


class Interactions:
    """Fixed-density Coulomb and exchange derivatives, including UKS hybrids."""

    def __init__(self, mf, correlation_aux):
        mol = mf.mol
        dfobj = getattr(mf, 'with_df', None)
        self.only_j = getattr(mf, 'only_dfj', False)
        exact = dfobj is None or self.only_j
        aux = None if dfobj is None else dfobj.auxmol
        if dfobj is not None and aux is None:
            raise ValueError('DF-SCF must supply its auxiliary molecule')
        n = mol.nao
        if correlation_aux is None and dfobj is not None:
            raise NotImplementedError('a fitted reference needs an explicit MP2 fit')
        m = ([] if correlation_aux is None else [correlation_aux.nao])
        if aux is not None:
            m.append(aux.nao)
        self.exchange, self.rsh_exchange = 1., 0.
        if hasattr(mf, 'xc'):
            omega, alpha, self.exchange = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
            if omega:
                # Match the SCF metric. An independently fitted short-range
                # operator differs from a difference of full and LR fits.
                if alpha == 0:
                    omega, self.exchange, self.rsh_exchange = -omega, 0., self.exchange
                else:
                    self.rsh_exchange = alpha-self.exchange
        if self.rsh_exchange and not exact:
            m.append(aux.nao)
        copies = 1+int(bool(self.rsh_exchange))
        estimate = 8.e-6*(sum(42*n*n*j + 24*j*j for j in m) + (copies*40*n**4 if exact else 0))
        if estimate > mf.max_memory - lib.current_memory()[0]:
            raise MemoryError(f'Dense integral derivatives need about {estimate:.0f} MB of working memory')
        self.correlation = Fit(mol, correlation_aux) if correlation_aux is not None else None
        self.fit = Fit(mol, aux) if aux is not None else None
        self.exact = Exact(mol) if exact else None
        if self.rsh_exchange:
            with mol.with_range_coulomb(omega):
                if exact:
                    self.ranged = Exact(mol)
                else:
                    with aux.with_range_coulomb(omega):
                        self.ranged = Fit(mol, aux)

    def potential(self, direction, dm, *, exact=None):
        """G'(P), G''(P) and the linear first derivative for a response density."""
        spin = dm.ndim == 3
        first = second = 0.
        contributions = []
        if self.fit is not None:
            b, m = self.fit.along(direction)
            n, _, p = b.shape
            z = solve(m, b.reshape(-1, p).T).T.reshape(n, n, p)

            def fitted(density):
                total = density.sum(axis=0) if spin else density
                j = einsum('ijp,p->ij', b, einsum('ijp,ij->p', z, total))
                if spin and not self.only_j:
                    return j - self.exchange*einsum('ikp,jlp,skl->sij', b, z, density, optimize=True)
                if self.only_j:
                    return j
                k = einsum('ikp,jlp,kl->ij', b, z, density, optimize=True)
                return j - .5*k

            a = fitted(dm)
            first, second = a.d, a.h
            contributions.append(lambda density: fitted(density).d)
        if self.exact is not None:
            def direct(g, density):
                if spin:
                    k = -self.exchange*np.einsum('ikjl,skl->sij', g, density)
                    return k if self.only_j else k + np.einsum('ijkl,skl->ij', g, density)
                k = -.5*np.einsum('ikjl,kl->ij', g, density)
                return k if self.only_j else k + np.einsum('ijkl,kl->ij', g, density)

            g1, g2 = self.exact.along(direction) if exact is None else exact
            first = first + direct(g1, dm)
            second = second + direct(g2, dm)
            contributions.append(lambda density: direct(g1, density))
        if self.rsh_exchange:
            if not spin:
                raise NotImplementedError('Range-separated exchange requires the spin-resolved driver')
            long, other = self.ranged.along(direction)
            if self.exact is not None:
                def exchange(density):
                    return -self.rsh_exchange*np.einsum('ikjl,skl->sij', long, density)

                first += exchange(dm)
                second -= self.rsh_exchange*np.einsum('ikjl,skl->sij', other, dm)
                contributions.append(exchange)
            else:
                nz, _, nq = long.shape
                right = solve(other, long.reshape(-1, nq).T).T.reshape(nz, nz, nq)

                def exchange_fit(density):
                    return -self.rsh_exchange*einsum(
                        'ikp,jlp,skl->sij', long, right, density, optimize=True)

                a = exchange_fit(dm)
                first = first + a.d
                second = second + a.h
                contributions.append(lambda density: exchange_fit(density).d)
        return first, second, lambda density: sum(f(density) for f in contributions)


class OneElectron:
    """Point-nucleus, moving AO one-electron integrals and repulsion."""

    def __init__(self, mf):
        mol = mf.mol
        self.ao = _atoms(mol)
        self.s1 = -mol.intor('int1e_ipovlp', comp=3)
        self.s11 = mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, mol.nao, mol.nao)
        with mol.with_common_orig((0., 0., 0.)):
            self.r1 = -mol.intor('int1e_irp', comp=9).reshape(3, 3, mol.nao, mol.nao)
            self.r11, self.r12 = (mol.intor(name, comp=27).reshape(3, 3, 3, mol.nao, mol.nao)
                                  for name in ('int1e_ipipr', 'int1e_iprip'))
        g, h = mf.nuc_grad_method(), mf.Hessian()
        self.h1, self.h2 = g.hcore_generator(), h.hcore_generator()
        self.en1 = g.grad_nuc()
        self.en2 = h.hess_nuc()

    def along(self, direction):
        v = direction[self.ao]
        w = v[:, None]-v
        ds = np.einsum('ijx,xij->ij', w, self.s1)
        d2s = np.einsum('ijx,ijy,xyij->ij', w, w, self.s11)
        a = np.einsum('jx,rxij->rij', v, self.r1)
        dr = a + a.swapaxes(1, 2)
        h = np.einsum('ix,iy,xyrij->rij', v, v, self.r11)
        h += np.einsum('ix,jy,xryij->rij', v, v, self.r12)
        d2r = h+h.swapaxes(1, 2)
        atoms = np.flatnonzero(np.any(direction, axis=1))
        dh, d2h = np.zeros_like(ds), np.zeros_like(ds)
        for i in atoms:
            dh += np.einsum('x,xij->ij', direction[i], self.h1(i))
            for j in atoms:
                d2h += np.einsum('x,y,xyij->ij', direction[i], direction[j], self.h2(i, j))
        en1 = np.sum(direction*self.en1)
        en2 = np.einsum('ix,jy,ijxy', direction, direction, self.en2)
        return (ds, d2s), (dr, d2r), (dh, d2h), (en1, en2)
