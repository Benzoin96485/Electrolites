"""Independent finite-periodic-field test of adiabatic KS plus TD-PT2.

Only a first derivative of the ground-state density functional is used.
The Fourier and RI machinery is shared with the independent MP2 finite
fields. No response equations or analytic XC kernels enter this solver.
"""
import numpy as np
from pyscf import ao2mo, dft

from benchmarks._mp2_floquet import PeriodicMP2


class PeriodicKS(PeriodicMP2):
    """Dense, small-grid, all-orbital Fourier reference for tiny molecules."""

    def __init__(self, mf, *, kinetic=None, **opts):
        if getattr(mf, 'with_df', None) is not None:
            raise ValueError('benchmark requires conventional KS')
        # Pass only the orbitals and bare integrals to the HF harness.
        super().__init__(mf.to_hf(), **opts)
        self.mf = mf
        self.kind = mf._numint._xc_type(mf.xc)
        self.current = self.kind == 'MGGA' and kinetic != 'plain'
        self.restricted = mf.mo_coeff.ndim == 2
        mo = np.asarray(mf.mo_coeff)
        if self.restricted:
            mo = mo[None]
        self.nspin = len(mo)
        mol, grids = mf.mol, mf.grids
        self.weight = grids.weights
        grad = dft.numint.eval_ao(mol, grids.coords, deriv=1)
        self.features, self.flux = [], []
        for c in mo:
            x, dx, dy, dz = grad @ c

            def outer(a, b):
                return a[:, :, None]*b[:, None, :]

            features = [outer(x, x)]
            if self.kind != 'LDA':
                features.extend(outer(x, y)+outer(y, x) for y in (dx, dy, dz))
            if self.kind == 'MGGA':
                features.append(.5*sum(outer(y, y) for y in (dx, dy, dz)))
            self.features.append(np.stack(features).reshape(-1, self.n**2))
            self.flux.append(np.stack([.5*(outer(x, y)-outer(y, x))
                                       for y in (dx, dy, dz)]).reshape(-1, self.n**2))
        self.nfeat = len(features)
        self.exchange = []
        omega, alpha, beta = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        for s in (0, 1):
            ex = beta*self.eri[s][s]
            if omega:
                with mol.with_range_coulomb(omega):
                    lr = mol.intor('int2e', aosym='s1')
                ex += (alpha-beta)*ao2mo.incore.general(lr, (mo[s % len(mo)],)*4)
            self.exchange.append(ex)

    def _linear(self, dm):
        vj = [sum(np.einsum('pqrs,trs->tpq', self.eri[i][k], dm[k]) for k in (0, 1))
              for i in (0, 1)]
        return np.stack([vj[i]-np.einsum('prqs,trs->tpq', self.exchange[i], dm[i])
                         for i in (0, 1)])

    def _nonlinear(self, dm):
        """Sample the full nonlinear semilocal potential in the time domain."""
        nfreq = dm.shape[1]
        nt = nfreq
        total = 2*nt-1
        ng = len(self.weight)
        order = np.arange(nfreq)-nfreq//2
        # For a cosine field the density at -theta is the transpose at
        # theta. Evaluate only unique time samples and verify this symmetry.
        phase = np.exp((-2j*np.pi/total)*np.outer(np.arange(total), order))
        spin_dm = dm.sum(axis=0, keepdims=True) if self.restricted else dm
        if np.max(abs(spin_dm-spin_dm[:, ::-1].swapaxes(-1, -2))) > 1.e-10:
            raise RuntimeError('inconsistent opposite density harmonics')
        density = phase[:nt] @ spin_dm.reshape(self.nspin, nfreq, -1)
        imag = density.imag.reshape(self.nspin, nt, self.n, self.n)
        if np.max(abs(imag+imag.swapaxes(-1, -2))) > 1.e-10:
            raise RuntimeError('complex time-even density')
        rho = np.stack([d.real @ f.T for d, f in zip(density, self.features)])
        rho = rho.reshape(self.nspin, nt, self.nfeat, ng).swapaxes(1, 2)
        if self.current:
            # j_p = i Tr[Q^T D]. j is real at real frequency and imaginary
            # upon continuation. The analytic square involves no conjugate.
            j = 1j*np.stack([d @ q.T for d, q in zip(density, self.flux)])
            j = j.reshape(self.nspin, nt, 3, ng)
            j2 = (j*j).sum(axis=2)
            if np.max(abs(j2.imag)) > 1.e-10:
                raise RuntimeError('invalid continued current')
            inv = np.where(rho[:, 0] > 1.e-12, 1./np.maximum(rho[:, 0], 1.e-12), 0.)
            rho[:, 4] -= .5*j2.real*inv
        args = np.ascontiguousarray(rho.reshape(self.nspin, self.nfeat, -1))
        if self.kind == 'LDA':
            args = args[:, 0]
        if self.restricted:
            args = args[0]
        exc, v = self.mf._numint.eval_xc_eff(self.mf.xc, args, deriv=1, xctype=self.kind,
                                             spin=self.nspin-1)[:2]
        energy = (exc.reshape(nt, ng)*rho[:, 0].sum(axis=0)) @ self.weight
        energy = (energy[0]+2*energy[1:].sum())/total
        v = v.reshape(self.nspin, self.nfeat, nt, ng)*self.weight
        if self.current:
            v[:, 0] += .5*v[:, 4]*j2.real*inv**2
        pot = []
        for s in range(self.nspin):
            m = v[s].swapaxes(0, 1).reshape(nt, -1) @ self.features[s]
            if self.current:
                odd = 1j*(v[s, 4]*inv[s])[:, None, :]*j[s]
                m = m + odd.reshape(nt, -1) @ self.flux[s]
            reverse = m[:0:-1].reshape(nt-1, self.n, self.n).swapaxes(-1, -2)
            values = np.vstack((m, reverse.reshape(nt-1, -1)))
            pot.append((phase.conj().T @ values/total).reshape(nfreq, self.n, self.n))
        vxc = np.stack(pot*2 if self.restricted else pot)
        if not np.iscomplexobj(dm):
            if np.max(abs(vxc.imag)) > 1.e-10:
                raise RuntimeError('complex potential at real frequency')
            vxc = vxc.real
        return energy, vxc

    def potential(self, dm):
        return self._linear(dm)+self._nonlinear(dm)[1]

    def _double_count(self, g, trial):
        # Remove <G> from the quasiorbital sum, then put back the actual
        # interaction energy, including the full nonlinear XC functional.
        return (np.einsum('snij,snji->', g-.5*self._linear(trial), trial[:, ::-1])
                - self._nonlinear(trial)[0])
