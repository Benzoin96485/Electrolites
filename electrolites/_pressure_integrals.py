"""Analytic static GOSTSHYP overlaps through second nuclear order.

Coordinates relative to the Gaussian center are z_A = R_A - c. At fixed
surface, z derivatives are just AO-center derivatives. A contracted
Cartesian derivative basis supplies the missing mixed derivatives to
libcint, and the heat equation supplies both area derivatives.
"""
from itertools import combinations_with_replacement

import numpy as np
from pyscf import df, gto
from scipy.sparse import csr_matrix

from .pressure import gaussian_shells

_WIDTH = np.pi*np.log(2.)


def _powers(ang):
    return list(combinations_with_replacement(range(3), ang))


def _factor(ang):
    # CINTcommon_fac_sp multiplies s and p Cartesian shells only.
    return np.sqrt((2*ang+1)/(4.*np.pi)) if ang < 2 else 1.


def _derivative_basis(mol):
    """Append Cartesian shells for the three spatial derivatives and Laplacian."""
    result = mol.copy(deep=False)
    result.cart = True
    shells, env = [], [mol._env]
    offset = len(mol._env)
    indexes = [([], [], []) for _ in range(3)]
    original = mol.ao_loc_nr(cart=True)
    size = 0
    for ib, shell in enumerate(mol._bas):
        ang = mol.bas_angular(ib)
        if ang > 10 or shell[gto.KAPPA_OF]:
            raise NotImplementedError('GOSTSHYP Hessians need scalar Gaussian AOs with l <= 10')
        nc, npg = mol.bas_nctr(ib), mol.bas_nprim(ib)
        for delta in (-1, 1):
            new = ang+delta
            if new < 0:
                continue
            row = shell.copy()
            row[gto.ANG_OF] = new
            if delta == 1:
                # Preserve the original contraction coefficients and primitive
                # normalizations, multiplying by -2 alpha before contraction.
                p = shell[gto.PTR_COEFF]
                coeff = mol._env[p:p+nc*npg].reshape(nc, npg)
                env.append((-2.*mol.bas_exp(ib)*coeff).ravel())
                row[gto.PTR_COEFF] = offset
                offset += nc*npg
            shells.append(row)
            powers, target = _powers(ang), _powers(new)
            scale = _factor(ang)/_factor(new)
            for k, (rows, cols, values) in enumerate(indexes):
                for i, power in enumerate(powers):
                    label = list(power)
                    if delta == 1:
                        label.append(k)
                        value = scale
                    elif k in label:
                        value = scale*label.count(k)
                        label.remove(k)
                    else:
                        continue
                    j = target.index(tuple(sorted(label)))
                    for contraction in range(nc):
                        rows.append(size+contraction*len(target)+j)
                        cols.append(original[ib]+contraction*len(powers)+i)
                        values.append(value)
            size += nc*len(target)
    split = len(mol._bas)+len(shells)
    transform = [csr_matrix((vals, (rows, cols)), shape=(size, original[-1]))
                 for rows, cols, vals in indexes]
    # For a homogeneous polynomial P of degree l, the polynomial in the
    # Laplacian of P exp(-alpha r^2) is lap(P) - 2 alpha (2l+3) P
    # + 4 alpha^2 r^2 P. Keep primitive coefficients inside contractions.
    rows, cols, values = [], [], []
    size = 0
    for ib, shell in enumerate(mol._bas):
        ang, nc, npg = mol.bas_angular(ib), mol.bas_nctr(ib), mol.bas_nprim(ib)
        for order in (0, 1, 2):
            new = ang-2+2*order
            if new < 0:
                continue
            row = shell.copy()
            row[gto.ANG_OF] = new
            if order:
                p = shell[gto.PTR_COEFF]
                coeff = mol._env[p:p+nc*npg].reshape(nc, npg)
                env.append(((-2.*mol.bas_exp(ib))**order*coeff).ravel())
                row[gto.PTR_COEFF] = offset
                offset += nc*npg
            shells.append(row)
            powers, target = _powers(ang), _powers(new)
            scale = _factor(ang)/_factor(new)
            for i, power in enumerate(powers):
                for k in range(1 if order == 1 else 3):
                    label = list(power)
                    if order == 0:
                        count = label.count(k)
                        if count < 2:
                            continue
                        label.remove(k)
                        label.remove(k)
                        value = scale*count*(count-1)
                    elif order == 1:
                        value = 2*ang+3
                    else:
                        label.extend([k, k])
                        value = scale
                    j = target.index(tuple(sorted(label)))
                    for contraction in range(nc):
                        rows.append(size+contraction*len(target)+j)
                        cols.append(original[ib]+contraction*len(powers)+i)
                        values.append(value)
            size += nc*len(target)
    result._env = np.concatenate(env)
    result._bas = np.vstack((mol._bas, shells)).astype(np.int32)
    lap = csr_matrix((values, (rows, cols)), shape=(size, original[-1]))
    return result, split, transform, lap


class Overlaps:
    """Integrals for one point block in a Cartesian AO representation."""

    def __init__(self, basis, block, coords, omega):
        self.mol = basis.work
        old = basis.mol.nbas
        self.original = (0, old)
        self.expanded = (old, basis.split)
        self.lap = (basis.split, self.mol.nbas)
        self.ng = len(block.points)
        self.omega = omega
        self.aux = gaussian_shells(coords, omega)
        for aux in self.aux:
            aux.cart = True

    def integral(self, which, op='int3c1e', bra=False, ket=False):
        i = self.expanded if bra else self.original
        j = self.expanded if ket else self.original
        return df.incore.aux_e2(self.mol, self.aux[which], intor=op, aosym='s1',
                                shls_slice=i+j+(0, self.ng))

    def channels(self, op='int3c1e'):
        """G and the three Cartesian components of grad G."""
        g = self.integral(0, op)
        p = self.integral(1, op).reshape(g.shape+(3,))
        return np.concatenate((g[..., None], p), axis=-1)

    def weighted(self, coeff, op, bra=False, ket=False):
        """Only the weighted sum of the channels is needed for the second derivative."""
        g = self.integral(0, op, bra, ket)
        g *= coeff[:, 0]
        p = self.integral(1, op, bra, ket).reshape(g.shape+(3,))
        g += np.einsum('...gi,gi->...g', p, coeff[:, 1:])
        return g


class GaussianBasis:
    """Integrate the mixed Fock derivative and explicit curvature at fixed AO D."""

    def __init__(self, mol, dm):
        self.mol = mol
        self.work, self.split, transform, lap = _derivative_basis(mol)
        self.u = None if mol.cart else mol.cart2sph_coeff()
        self.dm = dm if self.u is None else self.u @ dm @ self.u.T
        self.ddm = np.stack([t @ self.dm for t in transform])
        self.lap = lap @ self.dm
        self.gradgrad = sum(d @ t.T for d, t in zip(self.ddm, transform))
        ao = mol.aoslice_by_atom(ao_loc=mol.ao_loc_nr(cart=True))
        self.slices = [slice(i, j) for i, j in ao[:, 2:]]
        self.extra = []
        start = 0
        labels = self.work._bas[mol.nbas:self.split, gto.ATOM_OF]
        loc = self.work.ao_loc_nr(cart=True)[mol.nbas:]-len(self.dm)
        for atom in range(mol.natm):
            stop = loc[np.count_nonzero(labels <= atom)]
            self.extra.append(slice(start, stop))
            start = stop
        self.v1 = np.zeros((3*mol.natm, len(self.dm), len(self.dm)))

    def words(self):
        """Conservative per-point storage for original and shifted AO integrals."""
        nc, nd = self.ddm.shape[2], self.ddm.shape[1]
        integrals = max(48*nc*nc+16*nd*nc, 20*len(self.lap)*nc, 20*nd*nd)
        return integrals+12*(3*self.mol.natm)**2

    def fock_derivative(self):
        if self.u is None:
            return self.v1
        return self.u.T @ self.v1 @ self.u

    def first(self, integrals, matrices=None):
        """Reuse channel integrals for several densities on the same surface block."""
        dm = self.dm
        if matrices is None:
            val = integrals.channels()
            ip = integrals.channels('int3c1e_ip1')
            va = integrals.channels('int3c1e_p2')
            va *= -1./(4.*_WIDTH)
        else:
            val, ip, va = matrices
        m = np.einsum('ij,ijgc->gc', dm, val)
        ma = np.einsum('ij,ijgc->gc', dm, va)
        mz = np.stack([-2.*np.einsum('ij,xijgc->gcx', dm[s], ip[:, s])
                       for s in self.slices], axis=2).reshape(*m.shape, -1)
        return (m, mz, ma), (val, ip, va)

    def add_fock(self, block, matrices, coeff, dcoeff):
        """V = sum coeff M in AO pairs. Both factors move, at fixed AO density."""
        val, ip, va = matrices
        dv = self.v1
        dv += np.einsum('gcu,ijgc->uij', dcoeff, val, optimize=True)
        dv += np.einsum('gu,ijg->uij', block.a1, np.einsum('ijgc,gc->ijg', va, coeff),
                        optimize=True)
        bra = -np.einsum('xijgc,gc->xijg', ip, coeff)
        partial = -np.einsum('gxu,xijg->uij', block.c1, bra, optimize=True)
        for atom, s in enumerate(self.slices):
            partial[atom*3:atom*3+3, s] += bra[:, s].sum(axis=-1)
        dv += partial+partial.transpose(0, 2, 1)

    def second(self, integrals, coeff):
        """Contract M_zz, M_za and M_aa with D and energy weights, point by point."""
        n = self.mol.natm
        hzz = np.zeros((integrals.ng, n, 3, n, 3))
        hza = np.zeros((integrals.ng, n, 3))
        # Two spatial derivatives, on the same AO or on different AOs.
        same = integrals.weighted(coeff, 'int3c1e_ip1', bra=True)
        for i, s in enumerate(self.extra):
            hzz[:, i, :, i] = 2.*np.einsum('xijg,yij->gxy', same[:, s], self.ddm[:, s])
        del same
        pair = integrals.weighted(coeff, 'int3c1e_ip1', ket=True)
        for i, s in enumerate(self.slices):
            for j, t in enumerate(self.extra):
                hzz[:, i, :, j] += 2.*np.einsum('xijg,yji->gxy', pair[:, s, t], self.ddm[:, t, s])
        del pair
        # d_z = -grad on the AO, d_a = -p^2/(4 pi ln 2) on the Gaussian.
        mixed = integrals.weighted(coeff, 'int3c1e_p2', bra=True)
        for i, s in enumerate(self.extra):
            hza[:, i] = np.einsum('ijg,xij->gx', mixed[s], self.ddm[:, s])/(2.*_WIDTH)
        del mixed
        haa = self._area2(integrals, coeff)
        return hzz.reshape(-1, 3*n, 3*n), hza.reshape(-1, 3*n), haa

    def _area2(self, op, coeff):
        """Contract the second width derivative using the heat equation.

        Integrate three derivatives by parts: int rho lap^2 M =
        -int grad(lap rho) . grad M. Taking both Laplacians on the
        narrow auxiliary functions gives severe cancellation.
        """
        def term(aux, bra, ket, dm):
            x = df.incore.aux_e2(op.mol, aux, intor='int3c1e_ip1', aosym='s1',
                                 shls_slice=bra+ket+(0, op.ng))
            return np.einsum('xijg,ij->xg', x, dm).reshape(3, op.ng, -1)

        def half_grad_lap(aux):
            # lap rho / 2 = D_ij ((lap i) j + (grad i) . (grad j)).
            return (term(aux, op.lap, op.original, self.lap)
                    +term(aux, op.original, op.lap, self.lap.T)
                    +2.*term(aux, op.expanded, op.expanded, self.gradgrad))

        s, p = op.aux
        g = half_grad_lap(s)[:, :, 0]
        result = np.trace(half_grad_lap(p), axis1=0, axis2=2)*coeff[:, 0]
        # grad_i grad_j G = (4 omega^2 r_i r_j - 2 omega delta_ij) G.
        aux = s.copy()
        aux._bas[:, gto.ANG_OF] = 2
        aux._env[aux._bas[:, gto.PTR_COEFF]] *= _factor(0)
        d = half_grad_lap(aux)
        labels = _powers(2)
        for k in range(3):
            trace = sum(d[j, :, labels.index(tuple(sorted((k, j))))] for j in range(3))
            result += coeff[:, k+1]*(4.*op.omega**2*trace-2.*op.omega*g[k])
        return -2.*result/(4.*_WIDTH)**2
