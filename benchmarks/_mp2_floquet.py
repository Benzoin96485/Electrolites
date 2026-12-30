"""Small finite-field reference for dynamic MP2, independent of response code.

Solve the nonlinear periodic HF problem by diagonalizing the extended
Fourier-space Fock matrix. Evaluate the MP2 quasienergy directly with the
resulting quasiorbitals. This dense validation code needs small, spectrally
isolated systems, a tightly converged canonical HF reference and an exact
SCF ERI tensor. It does not call the analytic implementation.
"""
import numpy as np
from pyscf import ao2mo, df
from scipy.linalg import eig, eigh
from scipy.optimize import linear_sum_assignment


class PeriodicMP2:
    def __init__(self, mf, *, auxbasis, frozen=0, c_os=1., c_ss=1.):
        if hasattr(mf, 'xc') or getattr(mf, 'with_df', None) is not None:
            raise ValueError('the validation solver needs conventional Hartree-Fock')
        mol = mf.mol
        mo = np.asarray(mf.mo_coeff)
        if mo.ndim == 2:
            mo = np.stack([mo, mo])
        self.n = mo.shape[2]
        self.nocc = mol.nelec
        indices = [range(frozen)]*2 if isinstance(frozen, int) else frozen
        self.active = [np.setdiff1d(np.arange(n), list(inactive))
                       for n, inactive in zip(self.nocc, indices)]
        self.os, self.ss = c_os, c_ss
        self.h = [c.T @ mf.get_hcore() @ c for c in mo]
        r = mol.intor_symmetric('int1e_r', comp=3)
        self.r = [c.T @ r @ c for c in mo]
        eri = mol.intor('int2e', aosym='s1')
        self.eri = [[ao2mo.incore.general(eri, (s, s, t, t)) for t in mo] for s in mo]
        aux = df.addons.make_auxmol(mol, auxbasis)
        raw = df.incore.aux_e2(mol, aux, aosym='s1')
        self.inv = np.linalg.inv(aux.intor('int2c2e'))
        self.b = [np.einsum('ijp,ia,jb->abp', raw, c, c, optimize=True) for c in mo]

    def potential(self, dm):
        out = []
        for i in (0, 1):
            j = sum(np.einsum('pqrs,trs->tpq', self.eri[i][k], dm[k]) for k in (0, 1))
            ex = np.einsum('prqs,trs->tpq', self.eri[i][i], dm[i])
            out.append(j-ex)
        return np.stack(out)

    def _orbitals(self, f, omega, k):
        n, orders = self.n, np.arange(-k, k+1)
        # Fourier coefficients multiply exp(-i n omega t).
        op = f[orders[:, None]-orders+2*k].transpose(0, 2, 1, 3).reshape((len(orders)*n,)*2)
        op -= np.diag(np.repeat(orders, n)*omega)
        if not np.allclose(op, op.T, atol=2.e-10, rtol=0):
            raise RuntimeError('asymmetric Floquet matrix')
        e, u = eig(op) if np.iscomplexobj(op) else eigh(op)
        # Track the state of largest central harmonic weight per orbital.
        # Only used on nondegenerate examples in the perturbative regime.
        weights = abs(u[k*n:(k+1)*n])**2
        rows, cols = linear_sum_assignment(-weights)
        if np.min(weights[rows, cols]) < .45:
            raise RuntimeError('ambiguous quasiorbital assignment')
        v = u[:, cols]
        v = v/np.sqrt(np.einsum('ip,ip->p', v, v))
        if np.max(abs(v.T @ v-np.eye(n))) > 1.e-9:
            raise RuntimeError('nonorthogonal Floquet vectors')
        return e[cols], v.reshape(len(orders), n, n)

    def _density(self, c, k):
        d = np.zeros((2, 4*k+1, self.n, self.n), dtype=c.dtype)
        for s, n in enumerate(self.nocc):
            for i, a in enumerate(c[s, :, :, :n]):
                for j, b in enumerate(c[s, :, :, :n]):
                    d[s, i-j+2*k] += a @ b.T
        return d

    def _correlation(self, e, c, omega, k):
        # Direct Fourier convolution of the periodically transformed
        # two-electron integrals. 8*k+1 avoids aliasing all four MO factors.
        theta = np.arange(8*k+1)*2*np.pi/(8*k+1)
        phases = np.exp(-1j*np.outer(theta, np.arange(-k, k+1)))
        coeffs = []
        for s, n in enumerate(self.nocc):
            occ = np.einsum('tm,mpi->tpi', phases, c[s][:, :, self.active[s]])
            bra = np.einsum('tm,mpa->tpa', phases.conj(), c[s][:, :, n:])
            coeffs.append(np.einsum('tpi,tqa,pqP->tiaP', occ, bra, self.b[s], optimize=True))
        value = 0.
        for s, t in ((0, 1), (0, 0), (1, 1)):
            r = np.einsum('tiaP,PQ,tjbQ->tiajb', coeffs[s], self.inv, coeffs[t], optimize=True)
            if s == t:
                r = r-r.transpose(0, 1, 4, 3, 2)
            v = np.tensordot(phases.conj().T/len(theta), r, axes=1)
            ds = e[s][self.active[s], None] - e[s][self.nocc[s]:]
            dt = e[t][self.active[t], None] - e[t][self.nocc[t]:]
            for j, x in enumerate(v):
                denom = ds[:, :, None, None] + dt + (j-k)*omega
                if np.any(abs(denom) < 1.e-7):
                    raise RuntimeError('resonant Floquet denominator')
                # Opposite Fourier coefficients on the left equal the
                # right coefficients. Analytic continuation uses no conjugation.
                value += (self.os if s != t else self.ss*.25)*np.sum(x*x / denom)
        return value

    def _double_count(self, g, trial):
        return np.einsum('snij,snji->', g-.5*self.potential(trial), trial[:, ::-1])

    def solve(self, amplitude, omega, k=4):
        """Time-averaged (HF, correlation) at h(t)=h+2 amplitude.r cos(omega t)."""
        if not omega:
            raise ValueError('use nonzero omega for the periodic reference')
        n = self.n
        c = np.zeros((2, 2*k+1, n, n), dtype=np.result_type(omega, float))
        c[:, k] = np.eye(n)
        d = self._density(c, k)
        fields = np.zeros_like(d)
        fields[:, 2*k] = self.h
        fields[:, 2*k+1] = fields[:, 2*k-1] = np.einsum('x,sxij->sij', amplitude, self.r)
        history = []
        for cycle in range(140):
            g = self.potential(d)
            states = [self._orbitals(f, omega, k) for f in (g+fields)]
            e = np.stack([x for x, _ in states])
            c = np.stack([x for _, x in states])
            trial = self._density(c, k)
            err = trial-d
            if np.max(abs(err)) < 1.e-12:
                break
            # DIIS on all density harmonics of both spins.
            history.append((trial, err))
            history = history[-28:]
            d = trial
            if len(history) > 1:
                mat = np.stack([(r-err).ravel() for _, r in history[:-1]], axis=1)
                factors = np.linalg.lstsq(mat, -err.ravel(), rcond=1.e-12)[0]
                d = trial+sum(f*(v-trial) for f, (v, _) in zip(factors, history[:-1]))
        else:
            raise RuntimeError(f'periodic HF failed to converge (density error '
                               f'{np.max(abs(err)):.3g})')
        # Sum of occupied quasienergies with the mean-field double count removed.
        q = sum(x[:m].sum() for x, m in zip(e, self.nocc))
        q -= self._double_count(g, trial)
        value = np.array([q, self._correlation(e, c, omega, k)])
        if np.max(abs(value.imag)) > 2.e-10:
            raise RuntimeError('nonreal quasienergy')
        return value.real

    def derivative(self, direction, omega, step=.003, k=4):
        """Two steps plus Richardson for a directional response, HF and MP2."""
        v = np.asarray(direction)
        zero = self.solve(0.*v, omega, k)
        rows = []
        for h in (step, step/2):
            plus, minus = (self.solve(m*h*v, omega, k) for m in (1, -1))
            rows.append((zero-.5*(plus+minus))/h**2)
        return np.array([*rows, (4*rows[1]-rows[0])/3])


def weak_coupling(mf, omega, auxbasis, step=.01):
    """Order-two coefficient of exact minus TDHF at fixed spin Fock matrices.

    Tiny real DF-SCF determinants only. The spin-conserving Hamiltonian
    contains the same RI interaction as the mean field. Neither MP2 amplitudes
    nor differentiated orbitals nor quasienergies enter this calculation.
    """
    from pyscf.fci import cistring
    mol = mf.mol
    occ = mol.nelec
    c, eps = mf.mo_coeff, mf.mo_energy
    if c.ndim == 2:
        c, eps = np.stack([c, c]), np.stack([eps, eps])
    n = len(eps[0])
    dims = [cistring.num_strings(n, x) for x in occ]
    if np.prod(dims) > 100:
        raise ValueError('dense validation restricted to at most 100 determinants')
    aux = df.addons.make_auxmol(mol, auxbasis)
    raw = df.incore.aux_e2(mol, aux, aosym='s1')
    b = np.einsum('ijp,sia,sjb->sabp', raw, c, c, optimize=True).reshape(2*n*n, -1)
    eri = (b @ np.linalg.solve(aux.intor('int2c2e'), b.T)).reshape((2, n, n)*2)
    # Spin-resolved one-body excitation matrices in the product space.
    ops = []
    for s in (0, 1):
        links = cistring.gen_linkstr_index(range(n), occ[s])
        e = np.zeros((n, n, dims[s], dims[s]))
        for col, targets in enumerate(links):
            for p, q, row, sign in targets:
                e[p, q, row, col] = sign
        args = (e, np.eye(dims[1-s]))
        ops.append(np.kron(*args) if s == 0 else np.kron(*args[::-1]))
    ops = np.stack(ops)

    def one(h):
        return np.einsum('spq,spqij->ij', h, ops)

    # H(lambda) = F + lambda*(V - G). A scalar shift is immaterial.
    h0 = one(np.array([np.diag(x) for x in eps]))
    counter = np.zeros((2, n, n))
    for s in (0, 1):
        for t, m in enumerate(occ):
            counter[s] += np.einsum('pqii->pq', eri[s, :, :, t, :m, :m])
        counter[s] -= np.einsum('piiq->pq', eri[s, :, :occ[s], s, :occ[s], :])
    h = c.transpose(0, 2, 1) @ mf.get_hcore() @ c
    if np.max(abs(h+counter-np.array([np.diag(x) for x in eps]))) > 1.e-9:
        raise ValueError('inconsistent HF and two-electron Hamiltonians')
    # E_pq E_rt = normal ordered two-body term + delta_qr E_pt.
    h1 = .5*np.einsum('spqtrb,spqik,trbkj->ij', eri, ops, ops, optimize=True)
    h1 -= one(counter+.5*np.einsum('spqsqb->spb', eri))
    r = np.einsum('xij,sip,sjq->xspq', mol.intor_symmetric('int1e_r', comp=3), c, c)
    mu = np.stack([one(x) for x in r])

    # Spin-conserving TDHF A/B in an independent MO representation.
    pairs = [(s, i, a) for s, m in enumerate(occ) for i in range(m) for a in range(m, n)]
    field = np.array([r[:, s, a, i] for s, i, a in pairs]).T
    gap = np.diag([eps[s, a]-eps[s, i] for s, i, a in pairs])
    ka, kb = np.empty_like(gap), np.empty_like(gap)
    for u, (s, i, a) in enumerate(pairs):
        for v, (t, j, b) in enumerate(pairs):
            ka[u, v] = kb[u, v] = eri[s, a, i, t, j, b]
            if s == t:
                ka[u, v] -= eri[s, a, b, s, j, i]
                kb[u, v] -= eri[s, a, j, s, b, i]
    w2 = (omega*omega).real

    def difference(scale):
        energy, u = np.linalg.eigh(h0+scale*h1)
        d = energy[1:]-energy[0]
        transition = u[:, 0] @ mu @ u[:, 1:]
        exact = (transition*(2*d/(d*d-w2))) @ transition.T
        a, b = gap+scale*ka, scale*kb
        hf = 2*field @ np.linalg.solve(a+b-w2*np.linalg.inv(a-b), field.T)
        return exact-hf

    zero = difference(0.)
    rows = [(.5*(difference(x)+difference(-x))-zero)/x**2 for x in (step, step/2)]
    return np.array([*rows, (4*rows[1]-rows[0])/3])
