"""Small determinant-space controls for the CCSD magnetic response."""
import numpy as np
from pyscf import ao2mo

from benchmarks._cc_mcd_sos import faraday_from_states, magnetic, spectrum_from_states
from benchmarks._ccsd_quadratic_determinants import bracket, matrices, one_electron


class FiniteField:
    """Solve the full complex projected CCSD equations and LR Hessian in a field."""

    def __init__(self, mf, origin):
        self.h, self.electric, self.tau = matrices(mf)
        self.project = self.tau[:, :, 0]
        n = mf.mol.nao
        ops = one_electron(n, mf.mol.nelec)
        mo = (mf.mo_coeff, mf.mo_coeff) if mf.mo_coeff.ndim == 2 else mf.mo_coeff
        self.magnetic = np.zeros_like(self.electric, dtype=complex)
        for s, c in enumerate(mo):
            sector = slice(s*n, (s+1)*n)
            op = c.T @ magnetic(mf.mol, origin) @ c
            self.magnetic += np.einsum('xpq,pqij->xij', op, ops[sector, sector])
        self.nuc = mf.mol.energy_nuc()
        self.energy = np.real(self._stationary(np.zeros(3))[0][0, 0])+self.nuc

    def _stationary(self, field):
        h = self.h+np.einsum('k,kij->ij', field, self.magnetic)
        amp = np.zeros(len(self.tau), complex)
        ident = np.eye(len(h))
        for _ in range(30):
            t = np.einsum('p,pij->ij', amp, self.tau)
            # The exact exponentials terminate at fourth order for H4.
            t2 = t @ t
            even, odd = ident+.5*t2+t2 @ t2/24., t+t2 @ t/6.
            plus, minus = even+odd, even-odd
            bar = minus @ h @ plus
            r = self.project @ bar[:, 0]
            first = bracket(bar, self.tau)
            j = self.project @ first[:, :, 0].T
            if np.max(abs(r)) < 1.e-13:
                return bar, minus @ self.electric @ plus, j, first
            amp -= np.linalg.solve(j, r)
        raise RuntimeError('finite-field CCSD failed')

    def alpha(self, field, shifts):
        bar, d, j, first = self._stationary(field)
        left = np.eye(len(bar))[0]-np.linalg.solve(j.T, first[:, 0, 0]) @ self.project
        f = np.asarray([bracket(v, self.tau)[:, :, 0] @ left for v in first])
        eta = np.array([bracket(v, self.tau)[:, :, 0] @ left for v in d])
        xi = self.project @ d[:, :, 0].T

        def value(z):
            m = z*np.eye(len(j))
            mat = np.block([[j-m, np.zeros_like(j)], [f, j.T+m]])
            x, mult = np.split(np.linalg.solve(mat, -np.vstack([xi, eta.T])), 2)
            return -eta @ x-xi.T @ mult

        return np.stack([.5*(value(z)+value(-z.conjugate()).conj()) for z in shifts])

    def derivative(self, shifts, step):
        return np.stack([(self.alpha(a, shifts)-self.alpha(-a, shifts))/(2*step)
                         for a in step*np.eye(3)], axis=-1)


class FullCI:
    """Full CI in |p alpha, q beta> for a two-electron RHF reference."""

    def __init__(self, mf, origin):
        assert mf.mol.nelec == (1, 1)
        c = mf.mo_coeff
        n = c.shape[1]

        def lift(v):
            a = c.T @ v @ c
            return np.kron(a, np.eye(n))+np.kron(np.eye(n), a)

        h = lift(mf.get_hcore())
        g = ao2mo.kernel(mf.mol, c, compact=False).reshape((n,)*4)
        h += g.transpose(0, 2, 1, 3).reshape(h.shape)
        self.e, u = np.linalg.eigh(h)
        self.energy = self.e[0]+mf.mol.energy_nuc()
        self.r = np.asarray([u.T @ lift(v) @ u for v in mf.mol.intor('int1e_r')])
        self.k = np.asarray([u.T @ lift(v) @ u for v in magnetic(mf.mol, origin)])
        self.terms = faraday_from_states(self.e, -self.r, -self.k)

    def spectrum(self, z):
        return spectrum_from_states(self.e, self.r, self.k, z)
