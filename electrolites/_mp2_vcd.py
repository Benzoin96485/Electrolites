"""Analytic closed-shell MP2 derivatives for vibrational optical activity.

Spin-free spatial orbitals, real nuclear/electric derivatives and imaginary
magnetic/momentum derivatives divided by i. Two-electron integrals are in
chemist's order. The reference and virtual spaces are both transported.
"""
from numbers import Integral, Real

import numpy as np
from pyscf.gto.mole import NUC_MOD_OF, NUC_POINT

from ._population import array_module, host, real_array


def _transform(g, coeff):
    """Transform four consecutive indices. Only one four-index scratch at a time."""
    for c in coeff:
        g = (c.T @ g.reshape(g.shape[0], -1)).reshape(c.shape[1], *g.shape[1:])
        g = g.transpose(1, 2, 3, 0)
    return g


def _pair_sym(g, sign=1):
    """Complete the four derivative terms from a perturbation on the first bra."""
    g = g + sign*g.transpose(1, 0, 2, 3)
    return g + g.transpose(2, 3, 0, 1)


def _rotate(g, z, sign=1):
    """Pair derivative with a relative minus sign for an imaginary rotation."""
    if g.ndim == 5:
        out = array_module(g).empty_like(g)
        for j, channel in enumerate(g):
            out[j] = _rotate(channel, z, sign)
        return out
    return _pair_sym((z.T @ g.reshape(len(z), -1)).reshape(g.shape), sign)


def _jk_eri(g):
    """A single conventional tensor, or (J=K, MP2) / (J, K, MP2) in RI."""
    return (g, g) if g.ndim == 4 else (g[0], g[-2])


def _mp2_eri(g):
    return g if g.ndim == 4 else g[-1]


def _jk(g, d, xp):
    j, k = _jk_eri(g)
    return xp.einsum('pqrs,sr->pq', j, d)-.5*xp.einsum('prsq,rs->pq', k, d)


def _fock(g, o, xp):
    """Two-electron part at a fixed closed-shell occupation in the MO frame."""
    j, k = _jk_eri(g)
    return 2*xp.einsum('pqii->pq', j[:, :, o, o])-xp.einsum('piiq->pq', k[:, o, o, :])


def _bar(t):
    return 2*t-t.swapaxes(-2, -1)


def _dot(a, b):
    return a.ravel() @ b.ravel()


def _transpose_pair(t):
    return t.transpose(1, 0, 3, 2)


def _one_body(x, t, i, a, xp):
    """Action on excitation amplitudes of a generator inside o and v.

    Excited electrons transform as particles, the two holes as duals.
    The same action describes minus the derivative of the denominator.
    """
    g = (xp.einsum('ac,ijcb->ijab', x[a, a], t)
         - xp.einsum('ki,kjab->ijab', x[i, i], t))
    return g + _transpose_pair(g)


class _Response:
    """An in-core MP2 reference in the canonical MO basis."""

    def __init__(self, mf, frozen, hessian=False, *, work_arrays=13, interactions=None,
                 c_os=1., c_ss=1., ecp_path=None, allow_ecp=False):
        from .multipole import _reference

        if ecp_path is not None:
            from ._magnetic_ecp import check
            check(mf.mol, ecp_path)
        elif allow_ecp and mf.mol.has_ecp_soc():
            raise NotImplementedError('spin-orbit ECP channels require a spinor treatment')
        self.ecp_path = ecp_path
        xp = _reference(mf, 1.e-11, 1, allow_ecp=allow_ecp or ecp_path is not None)
        if (hasattr(mf, 'field_components')
                or (interactions is None and getattr(mf, 'with_df', None) is not None)):
            raise NotImplementedError('specify an unperturbed reference and an explicit MP2 fit '
                                      'for density-fitted SCF')
        if any(isinstance(k, bool) or not isinstance(k, Real) for k in (c_os, c_ss)):
            raise ValueError('MP2 scale factors must be finite real numbers')
        try:
            self.c_os, self.c_ss = float(c_os), float(c_ss)
        except OverflowError as exc:
            raise ValueError('MP2 scale factors must be finite real numbers') from exc
        if not np.isfinite((self.c_os, self.c_ss)).all():
            raise ValueError('MP2 scale factors must be finite real numbers')
        self.interactions = interactions
        self.xp = xp
        self.mol = mol = mf.mol
        if (not mf.istype('RHF') or mf.mo_coeff.ndim != 2 or hasattr(mf, 'xc')
                or mol.spin or mol.natm < 2 or mol.symmetry):
            raise NotImplementedError('requires a molecular closed-shell RHF reference without symmetry')
        n, no = mol.nao, mol.nelectron//2
        if (mf.mo_coeff.shape != (n, n) or no >= n or no < 1 or
                not np.all(host(mf.mo_occ)[:no] == 2)):
            raise ValueError('use a complete MO basis with occupied orbitals first and virtuals')
        if isinstance(frozen, bool) or not isinstance(frozen, Integral) or not 0 <= frozen < no:
            raise ValueError('frozen must count leading occupied orbitals and leave an active pair')
        self.frozen = frozen = int(frozen)
        self.o, self.i, self.a = o, i, a = slice(0, no), slice(frozen, no), slice(no, n)
        self.k = slice(0, frozen)
        self.c = c = real_array(xp, mf.mo_coeff, 'orbital coefficients')
        self.e = e = real_array(xp, mf.mo_energy, 'orbital energies')
        if e.shape != (n,) or float(e[a].min()-e[o].max()) < 1.e-8:
            raise ValueError('invalid orbital energies or occupied-virtual gap')
        if frozen and float(e[i].min()-e[self.k].max()) < 1.e-8:
            raise ValueError('the frozen core cuts a degenerate occupied shell')
        metric = c.T @ xp.asarray(mf.get_ovlp()) @ c
        if float(abs(metric-xp.eye(n)).max()) > 1.e-8:
            raise ValueError('nonorthonormal reference orbitals')
        # This is an in-core method. Avoid allocating the first tensor if
        # even the estimated simultaneous four-index work would exceed the budget.
        # The Hessian retains one active-pair tensor per Cartesian motion.
        # All first derivatives of four-index integrals are consumed in turn.
        words = work_arrays*n**4 if interactions is None else interactions.words(work_arrays, hessian)
        required = 8*(words + (10*mol.natm*(no-frozen)**2*(n-no)**2 if hessian else 0))
        if required > mf.max_memory*1.e6:
            raise MemoryError(f'in-core MP2 response needs about {required/1.e6:.0f} MB')
        if xp is not np:
            from gpu4pyscf.lib.cupy_helper import get_avail_mem
            if required > get_avail_mem():
                raise MemoryError('insufficient GPU memory for the in-core response')
        # GPU4PySCF 1.8.1 builds the nuclear potential from point charges.
        # For a transported finite-nucleus reference use the same libcint
        # nucleus model as the AO derivative integrals. Keep explicit hcore
        # overrides and verify stationarity below in either case.
        extended = mol.nucmod or np.any(mol._atm[:, NUC_MOD_OF] != NUC_POINT)
        if xp is not np and extended and 'get_hcore' not in vars(mf):
            from pyscf.scf.hf import get_hcore
            hcore = get_hcore(mol)
        else:
            hcore = mf.get_hcore()
        self.h = c.T @ xp.asarray(hcore) @ c
        if interactions is None:
            self.g = g = _transform(xp.asarray(mol.intor('int2e', aosym='s1')), [c]*4)
        else:
            self.g = g = interactions.build(c)
        canonical = float(abs(self.h + _fock(g, o, xp)-xp.diag(e)).max())
        if not np.isfinite(canonical) or canonical > 1.e-6:
            raise ValueError(f'canonical RHF orbitals required (Fock residual {canonical:.3g})')
        self.canonical = canonical
        self.residual = 0.
        self.gap = e[a, None]-e[o]
        self._solvers = {}
        delta = e[i, None]-e[a]
        self.den = delta[:, None, :, None] + delta[None, :, None, :]
        v = self._pair(g)
        self.t = t = v/self.den
        self.tau = tau = self.weight(t)
        self.emp2 = float(_dot(tau, v))
        self.d0 = 2*xp.eye(n)
        self.d0[a, a] = 0.
        self.p = p = xp.zeros((n, n))
        p[i, i] = -2*xp.einsum('ikab,jkab->ij', tau, t)
        p[a, a] = 2*xp.einsum('ijac,ijbc->ab', tau, t)
        # Only the ordinary MP2 state is normalized for the separate
        # wavefunction VCD calculation. Scaling applies to energy derivatives.
        if self.c_os == self.c_ss == 1.:
            self.norm2 = 1.+_dot(tau, t)
            self.density = self.d0+p/self.norm2
        self.relaxed = self._adjoint()

    def weight(self, t):
        """Left amplitudes for linear spin-component scaling of the MP2 energy."""
        if self.c_os == self.c_ss == 1.:
            return _bar(t)
        return self.c_os*t+self.c_ss*(t-t.swapaxes(-1, -2))

    def _pair(self, g):
        """Double excitation matrix element (ai|bj), in ijab order."""
        return _mp2_eri(g)[self.a, self.i, self.a, self.i].transpose(1, 3, 0, 2)

    def _d_pair(self, g, z, odd=False):
        """Orbital derivative of the excitation block without forming all of dG."""
        g = _mp2_eri(g)
        a, i, xp = self.a, self.i, self.xp
        u = xp.einsum('pa,pibj->ijab', z[:, a], g[:, i, a, i])
        w = xp.einsum('pi,apbj->ijab', z[:, i], g[a, :, a, i])
        b = w-u if odd else w+u
        return b+_transpose_pair(b)

    def _solve(self, rhs, odd, *, triplet=False):
        """Factor each restricted orbital Hessian once."""
        xp, g, a, o = self.xp, self.g, self.a, self.o
        key = odd, triplet
        if key not in self._solvers:
            if xp is np:
                from scipy import linalg
            else:
                from cupyx.scipy import linalg
            gj, gk = _jk_eri(g)
            b = gk[a, o, a, o]
            m = -gk[a, a, o, o].transpose(0, 2, 1, 3)
            if odd:
                m += b.transpose(0, 3, 2, 1)
            elif triplet:
                m -= b.transpose(0, 3, 2, 1)
            else:
                m += 4*gj[a, o, a, o]-b.transpose(0, 3, 2, 1)
            m = xp.ascontiguousarray(m.reshape(self.gap.size, -1))
            m.ravel()[::len(m)+1] += self.gap.ravel()
            self._solvers[key] = m, linalg.lu_factor(m), linalg.lu_solve
        h, lu, solve = self._solvers[key]
        x = solve(lu, -rhs.ravel())
        err = float(abs(h @ x + rhs.ravel()).max())
        if not np.isfinite(err) or err > 1.e-8:
            raise RuntimeError(f'poorly conditioned RHF response (residual {err:.3g})')
        self.residual = max(self.residual, err)
        return x.reshape(self.gap.shape)

    def _adjoint(self):
        """Relax the MP2 density with respect to active-core and VO rotations."""
        xp, g, tau, p = self.xp, _mp2_eri(self.g), self.tau, self.p
        a, i, k, o = self.a, self.i, self.k, self.o
        w = xp.zeros_like(p)
        w[:, a] = 4*xp.einsum('ijab,pibj->pa', tau, g[:, i, a, i])
        w[:, i] = 4*xp.einsum('ijab,apbj->pi', tau, g[a, :, a, i])
        w -= w.T.copy()
        d = p.copy()
        if self.frozen:
            d[i, k] = -.5*w[i, k]/(self.e[i, None]-self.e[k])
            d[k, i] = d[i, k].T
        d[a, o] = .5*self._solve(w[a, o]+4*_jk(self.g, d, xp)[a, o], False)
        d[o, a] = d[a, o].T
        return d

    def orbitals(self, explicit, odd=False, *, triplet=False):
        """Return the orthonormal rotation, density change and relaxed Fock derivative."""
        a, o, i, k = self.a, self.o, self.i, self.k
        z = self.xp.zeros_like(self.h)
        z[a, o] = self._solve(explicit[a, o], odd, triplet=triplet)
        z[o, a] = (1 if odd else -1)*z[a, o].T
        d = z @ self.d0-self.d0 @ z
        if triplet:
            # d is the alpha minus beta response. Each spin sees only
            # exchange from its own density, with no induced Coulomb term.
            _, keri = _jk_eri(self.g)
            f = explicit - .5*self.xp.einsum('prsq,rs->pq', keri, d)
        else:
            f = explicit + _jk(self.g, d, self.xp)
        if self.frozen:
            z[i, k] = -f[i, k]/(self.e[i, None]-self.e[k])
            z[k, i] = (1 if odd else -1)*z[i, k].T
        f += (self.e[:, None]-self.e)*z
        residual = float(abs(f[a, o]).max())
        if self.frozen:
            residual = max(residual, float(abs(f[i, k]).max()))
        if not np.isfinite(residual) or residual > 1.e-8:
            raise RuntimeError(f'nonstationary MO derivative ({residual:.3g})')
        self.residual = max(self.residual, residual)
        return z, d, f

    def amplitudes(self, pair, f):
        return (pair+_one_body(f, self.t, self.i, self.a, self.xp))/self.den

    def field(self, operator, odd):
        z, d, f = self.orbitals(operator, odd)
        t1 = self.amplitudes(self._d_pair(self.g, z, odd), f)
        return z, d, t1

    def overlap(self, x, tx, y, ty):
        """Overlap of real and imaginary derivatives of the normalized MP2 state.

        In this transported frame only occupied-virtual and active-core
        rotations survive. Acting on a double excitation, the former produces
        singles and triples, the latter a frozen hole. Both are orthogonal
        to an active amplitude derivative. The remaining orbital product is
        half a commutator, since X is skew-symmetric and Y is symmetric.
        """
        n = self.norm2
        full = .5*_dot(self.density, y @ x-x @ y)
        full += _dot(_bar(tx), ty)/n
        full -= _dot(self.tau, tx)*_dot(self.tau, ty)/n**2
        return full

    def _mixed(self, dr, dg, df, tx, field):
        """Mixed energy derivative from first responses (2n+1 Lagrangian)."""
        z, d, te = field
        mixed = dr + df @ z-z @ df + _jk(dg, d, self.xp)
        y = _dot(self.d0, dr) + _dot(self.relaxed, mixed)
        y += 2*_dot(self.tau, self._d_pair(dg, z))
        return y + 2*_dot(self.weight(te), tx*self.den)

    def _nuclear(self, atom, axis, hcore, ip, ds, curvature):
        """Move the atom, then relax the orbitals in a parallel-transport frame."""
        mol, xp, c = self.mol, self.xp, self.c
        p, q = mol.aoslice_by_atom()[atom, 2:]
        # Remove <p|d q> from the bare AO derivative. The remaining basis
        # motion lies outside the finite MO space, including for virtuals.
        b = c.T @ ds[axis, p:q].T @ c[p:q]
        dh = c.T @ hcore[axis] @ c
        if self.interactions is None:
            dg = _pair_sym(_transform(ip[axis, p:q], [c[p:q], c, c, c]))
        else:
            v = xp.zeros((mol.natm, 3))
            v[atom, axis] = 1.
            dg = self.interactions.derivative(v)
        if curvature is not None:
            wbare = curvature.w(dh, dg)
        dh -= b.T @ self.h+self.h @ b
        dg -= _rotate(self.g, b)
        z, _, df = self.orbitals(dh+_fock(dg, self.o, xp))
        dh += self.h @ z-z @ self.h
        dg += _rotate(self.g, z)
        pair = self._pair(dg)
        tx = self.amplitudes(pair, df)
        if curvature is not None:
            curvature.append(b, z-b, wbare, dh, dg, tx)
        grad = .5*_dot(self.d0, dh+df) + 2*_dot(self.tau, pair)+_dot(self.p, df)
        return z-b, z, dg, df, tx, grad

    def london_integrals(self, ecp1=None):
        """Explicit odd MO integral derivatives divided by i."""
        mol, xp, c = self.mol, self.xp, self.c
        h = -.5*mol.intor('int1e_giao_irjxp', 3)
        h -= mol.intor_asymmetric('int1e_ignuc', 3)+mol.intor('int1e_igkin', 3)
        if self.ecp_path is not None:
            if ecp1 is None:
                from ._magnetic_ecp import derivatives
                ecp1, _ = derivatives(mol, None, self.ecp_path)
            h += ecp1

        def conventional():
            for eri in mol.intor('int2e_ig1', comp=3, aosym='s1'):
                term = _transform(-xp.asarray(eri), [c]*4)
                yield term+term.transpose(2, 3, 0, 1)

        ig = conventional() if self.interactions is None else self.interactions.london()
        for op, dg in zip(h, ig, strict=True):
            yield c.T @ xp.asarray(op) @ c, dg

    def _london(self, r, centers):
        """Magnetic response in an orthonormal frame transported with the AOs.

        Divide each derivative by i. L is the ket connection. Subtracting
        L from the MO coefficient derivative removes every in-span basis
        derivative. The remaining orbital derivative is symmetric.
        """
        from ._vcd import _london

        c, xp = self.c, self.xp
        connection = c.T @ _london(r, centers, xp) @ c
        fields = []
        for lket, (op, dg) in zip(connection, self.london_integrals(), strict=True):
            dh = op + lket.T @ self.h - self.h @ lket
            dg += _rotate(self.g, lket, sign=-1)
            z, d, f = self.orbitals(dh+_fock(dg, self.o, xp), odd=True)
            t1 = self.amplitudes(self._pair(dg)+self._d_pair(self.g, z, True), f)
            fields.append((z, d, t1))
            del dg
        return fields, connection

    def _expectation(self, tx, dip, dip1):
        """Electric derivative matched to the normalized wavefunction AAT."""
        xp, i, a = self.xp, self.i, self.a
        # Only the symmetric density change contributes to a real dipole.
        # Interchanging the differentiated and undifferentiated amplitudes
        # yields a transpose under contraction with the spin-adapted pair.
        p = xp.zeros_like(self.p)
        p[i, i] = -4*xp.einsum('ikab,jkab->ij', self.tau, tx)
        p[a, a] = 4*xp.einsum('ijac,ijbc->ab', self.tau, tx)
        change = (p-2*_dot(self.tau, tx)*self.p/self.norm2)/self.norm2
        return (xp.einsum('pq,ypq->y', self.density, dip1)
                + xp.einsum('pq,ypq->y', change, dip))

    def _outside(self, ds, dr, centers, connection, rows):
        """Contract the overlap <d_R chi|(1-P_MO)|d_B chi> with the 1-RDM."""
        from ._vcd import _london

        xp, c = self.xp, self.c
        left = c[rows].T
        mixed = left @ _london(dr[:, rows], centers, xp) @ c
        mixed -= (left @ ds[rows] @ c) @ connection
        return xp.einsum('pq,ypq->y', self.density, mixed)

    def _gradient(self):
        """Fresh host driver for the nuclear derivative of the one-electron integrals."""
        from pyscf import lib, scf

        grad = scf.RHF(self.mol).nuc_grad_method()
        if len(self.mol._ecpbas):
            from ._scalar_ecp import ScalarECPGrad
            lib.set_class(grad, (ScalarECPGrad, type(grad)))
        return grad

    def tensors(self, origin, curvature=None, *, gauge='common', electric_only=False):
        """Energy dipole and APT with optional normalized-state VCD responses."""
        if not electric_only and len(self.mol._ecpbas) and self.ecp_path is None:
            raise NotImplementedError('scalar ECP magnetic response requires ecp_path')

        mol, c, xp = self.mol, self.c, self.xp
        n = mol.nao
        slices = mol.aoslice_by_atom()[:, 2:]
        charges = mol.atom_charges()
        nuclear = charges[:, None, None]*np.eye(3)
        polar = xp.asarray(nuclear)
        if electric_only:
            polar_hf = polar.copy()
        else:
            positions = mol.atom_coords()-origin
            expectation = polar.copy()
            axial = xp.asarray(.25*np.cross(positions[:, None], nuclear))
            velocity = polar.copy()
        r = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
        dip = c.T @ r @ c
        d = self.d0+self.relaxed
        moment = xp.asarray(charges @ mol.atom_coords())-xp.einsum('pq,xpq->x', d, dip)
        if not electric_only:
            moment_exp = moment + xp.einsum('pq,xpq->x', d-self.density, dip)
            if self.ecp_path is not None:
                from ._ecp_current import moments
                current, first, _ = moments(mol, origin, self.ecp_path, gauge == 'common')
            if gauge == 'london':
                centers = xp.asarray(np.repeat(positions, slices[:, 1]-slices[:, 0], axis=0))
                odd, connection = self._london(r, centers)
            else:
                with mol.with_common_orig(origin):
                    b = -.5*xp.asarray(mol.intor('int1e_cg_irxp', comp=3, hermi=2))
                if self.ecp_path is not None:
                    # The current integrates from ket to bra. Divide
                    # the Hamiltonian derivative by i, reversing the path.
                    i, j = [1, 2, 0], [2, 0, 1]
                    b -= .5*xp.asarray(first[i, j]-first[j, i])
                odd = [self.field(op, True) for op in c.T @ b @ c]
        ds = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
        # <p|-grad|q> equals <grad p|q>.
        efield = [self.field(op, False) for op in dip]
        if not electric_only:
            momentum = -ds
            if self.ecp_path is not None:
                # p/i = -grad, plus [V, r]. Keep the derivative of the
                # overlap (ds) separate from the physical velocity.
                momentum -= xp.asarray(current)
            odd.extend(self.field(op, True) for op in c.T @ momentum @ c)
        dr = -xp.asarray(mol.intor('int1e_irp', comp=9)).reshape(3, 3, n, n)
        dr = dr.transpose(1, 0, 3, 2)
        ip = None
        if self.interactions is None:
            ip = -xp.asarray(mol.intor('int2e_ip1', comp=3, aosym='s1'))
        grad = self._gradient()
        hd = grad.hcore_generator(mol)
        gradient = xp.asarray(grad.grad_nuc())
        for atom, (p, q) in enumerate(slices):
            hcore = xp.asarray(hd(atom))
            for axis in range(3):
                u, x, dg, df, tx, g = self._nuclear(atom, axis, hcore, ip, ds, curvature)
                gradient[atom, axis] += g
                left = c[p:q].T @ dr[axis, :, p:q] @ c + u.T @ dip
                dip1 = left + left.swapaxes(1, 2)
                for k in range(3):
                    polar[atom, axis, k] -= self._mixed(dip1[k], dg, df, tx, efield[k])
                if electric_only:
                    polar_hf[atom, axis] -= xp.einsum('pq,ypq->y', self.d0, dip1)
                    del dg
                    continue
                expectation[atom, axis] -= self._expectation(tx, dip, dip1)
                if gauge == 'london':
                    axial[atom, axis] += self._outside(ds[axis], dr[axis], centers,
                                                       connection, slice(p, q))
                for k, (y, _, ty) in enumerate(odd):
                    if k < 3:
                        axial[atom, axis, k] += self.overlap(x, tx, y, ty)
                    else:
                        velocity[atom, axis, k-3] += 2*self.overlap(x, tx, y, ty)
                del dg
        data = dict(apt=host(polar), dipole=host(moment), gradient=host(gradient),
                    e_corr=self.emp2, frozen=self.frozen, origin=origin.copy(),
                    response_residual=self.residual, canonical_residual=self.canonical,
                    backend='cpu' if xp is np else 'gpu')
        if electric_only:
            data.update(apt_hf=host(polar_hf), apt_corr=host(polar-polar_hf))
        else:
            data.update(apt_velocity=host(velocity), aat=host(axial),
                        apt_expectation=host(expectation), dipole_expectation=host(moment_exp),
                        gauge=gauge, norm_squared=float(self.norm2))
            if self.ecp_path is not None:
                data.update(ecp_path=self.ecp_path, velocity_convention='nonlocal')
        return data
