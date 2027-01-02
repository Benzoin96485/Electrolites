"""CC3 linear response: excitation energies, transition strengths, polarizability.

    from electrolites.cc3_response import CC3
    cc = CC3(mf, frozen=1)                     # RHF or UHF, CPU or GPU
    s = cc.singlets(4)                         # RHF. triplets(4), or states(4) for UHF
    print(s['energy'], s['oscillator_strength'])
    a = cc.polarizability([0., .0656, .1j])
    print(a['isotropic'])

The singles and doubles are the unknowns. The triples are rebuilt in
batches at every step. method='ccsd' runs the same equations without them.
Equations, limits and checks: docs/M3_CC3_RESPONSE.md.
"""
from numbers import Integral, Real

import numpy as np
from pyscf.lib import logger

from . import cc_triples as ct
from ._cc3_equations import Equations, antisymmetrize
from ._cc_spectrum import c6, response
from ._population import host

__all__ = ['CC3', 'polarizability', 'c6']

METHODS = ('cc3', 'ccsd')


def _positive(**values):
    for name, v in values.items():
        if isinstance(v, bool) or not isinstance(v, Integral) or v < 1:
            raise ValueError(f'{name} must be a positive integer')


class _Space:
    """Flat vectors of the metric L1.R1 + L2.R2/4."""

    def __init__(self, eq, parity=1):
        self.eq, self.xp, self.n1, self.parity = eq, eq.xp, eq.d1.size, parity
        d1 = eq.xp.where(eq.m1, eq.d1, 1.)
        d2 = eq.xp.where(eq.m2, eq.d2, 1.)
        self.diag = eq.xp.concatenate([d1.ravel(), d2.ravel()])

    def pack(self, r):
        return self.xp.concatenate([r[0].ravel(), .5*r[1].ravel()])

    def unpack(self, v):
        return (v[:self.n1].reshape(self.eq.d1.shape),
                2*v[self.n1:].reshape(self.eq.d2.shape))

    def clean(self, v):
        """Remove rounding errors outside the allowed amplitudes.

        A closed shell keeps one spin multiplicity. Otherwise the iterations
        for singlets would drift to lower triplets. Triplets with M_S = 0
        are odd under the exchange of alpha and beta. Singlets are even, and
        their same-spin doubles follow from the opposite-spin ones, which
        excludes quintets.
        """
        eq = self.eq
        r1, r2 = self.unpack(v)
        r1, r2 = r1*eq.m1, antisymmetrize(r2)*eq.m2
        if eq.restricted:
            r1, r2 = (.5*(x+self.parity*eq.flip(x)) for x in (r1, r2))
            if self.parity > 0:
                (i, j), (a, b) = eq.occ, eq.vir
                same = r2[i, j, a, b]-r2[i, j, a, b].swapaxes(2, 3)
                r2[i, i, a, a] = r2[j, j, b, b] = same
        return self.pack((r1, r2))

    def precondition(self, v, shift):
        d = self.diag-shift
        if np.iscomplexobj(shift):
            return v/d
        small = abs(d) < .05
        return v/self.xp.where(small, self.xp.where(d < 0, -.05, .05), d)


class _Basis:
    """Orthonormal vectors and their images under a linear map."""

    def __init__(self, space, action, size, dtype=float):
        xp, n = space.xp, space.diag.size
        self.space, self.action, self.xp, self.m = space, action, xp, 0
        size = min(size, n)
        self.v, self.w = xp.empty((size, n), dtype), xp.empty((size, n), dtype)

    @property
    def full(self):
        return self.m == len(self.v)

    def add(self, x):
        xp, v = self.xp, self.v[:self.m]
        norm = float(xp.linalg.norm(x))
        if self.full or not norm > 0:
            return False
        x = self.space.clean(x/norm)
        for _ in range(3):
            x = x-(v.conj() @ x) @ v
            norm = float(xp.linalg.norm(x))
            if norm < 1e-10:
                return False
            x = x/norm
        self.v[self.m] = x
        self.w[self.m] = self.action(x)
        self.m += 1
        return True

    def vectors(self):
        return self.v[:self.m], self.w[:self.m]


def _linear(space, action, b, shift, tol, max_space, max_cycle, guess=()):
    """Solve A x = b for the rows of b by minimal residuals, with restarts."""
    xp = space.xp
    dtype = complex if np.iscomplexobj(shift) or b.dtype.kind == 'c' else float
    scale = np.maximum(host(xp.linalg.norm(b, axis=1)), 1e-12)
    x, r, steps = xp.zeros(b.shape, dtype), b.astype(dtype), 0
    new, error = list(guess), np.inf
    while True:
        basis = _Basis(space, action, max(max_space, 3*len(b)), dtype)
        x0, r0 = x, r
        while not basis.full:
            active = np.nonzero(host(xp.linalg.norm(r, axis=1))/scale > tol)[0]
            if not len(active):
                break
            new = new+[space.precondition(r[int(k)], shift) for k in active]
            added = sum([basis.add(v) for v in new])
            new = []
            steps += added
            if not added:
                break
            v, w = basis.vectors()
            s = w.conj() @ w.T
            c = xp.linalg.solve(s, w.conj() @ r0.T).T
            x, r = x0+c @ v, r0-c @ w
            if steps >= max_cycle*len(b):
                break
        # Accept only the explicit residual.
        r = b-xp.stack([action(v) for v in x])
        last, error = error, float((host(xp.linalg.norm(r, axis=1))/scale).max())
        if error <= 2*tol:
            return x, error
        if steps >= max_cycle*len(b) or error > .5*last:
            raise RuntimeError(f'CC3 linear equations stopped at relative residual {error:.2g}')


def _eigen(space, action, guess, pick, n, tol, max_space, max_cycle):
    """Davidson for n eigenpairs chosen by pick(values, vectors, basis)."""
    xp = space.xp
    basis = _Basis(space, action, max(max_space, 4*len(guess)))
    new, x = list(guess), []
    for _ in range(max_cycle):
        if basis.m+len(new) > len(basis.v) and len(basis.v) < space.diag.size:
            basis = _Basis(space, action, len(basis.v))
            new = list(x)+new
        added = sum([basis.add(v) for v in new])
        v, w = basis.vectors()
        e, c = np.linalg.eig(host(v @ w.T))
        k = pick(e, c, v)
        if len(k) < n:
            raise RuntimeError('the requested excitation energies are complex')
        e, c = e[k], c[:, k]
        # Rounding can turn degenerate roots into a conjugate pair. Its real and
        # imaginary parts span the same space. The residual contains Im(e), so
        # a true pair does not pass as converged.
        c = np.where(e.imag < 0, c.imag, c.real)
        c /= np.linalg.norm(c, axis=0)
        e = e.real
        cx = xp.asarray(c.T)
        x = cx @ v
        r = cx @ w-xp.asarray(e)[:, None]*x
        norm = host(xp.linalg.norm(r, axis=1))
        if (norm[:n] < tol).all():
            return e, x, float(norm[:n].max())
        if not added:
            break
        new = [space.precondition(r[m], e[m]) for m in range(len(k)) if norm[m] >= tol]
    raise RuntimeError('CC3 eigenvalue iteration did not converge')


def _real(e):
    return abs(e.imag) < 1e-3


class CC3:
    """Ground state, multipliers and linear response of CC3 on fixed orbitals.

    mf        converged RHF or UHF object of PySCF or GPU4PySCF.
    method    'cc3', or 'ccsd' for the same equations without triples.
    frozen    number of lowest orbitals, or a list, as in PySCF.
    auxbasis  None: exact integrals. 'auto' or a name: fitted integrals.
    device    'cpu', 'gpu' or None to follow the SCF object.
    """

    def __init__(self, mf, method='cc3', *, frozen=0, auxbasis=None, device=None,
                 tol=1e-8, max_cycle=100, max_space=60, max_memory=None, batch=None):
        if method not in METHODS:
            raise ValueError(f'method must be one of {METHODS}')
        if device not in (None, 'cpu', 'gpu'):
            raise ValueError("device must be 'cpu' or 'gpu'")
        if not isinstance(tol, Real) or isinstance(tol, bool) or not 0 < tol < 1e-2:
            raise ValueError('tol must lie between 0 and 0.01')
        _positive(max_cycle=max_cycle, max_space=max_space)
        calc = ct.IterativeCC(mf, 'cc3', frozen=frozen or None, auxbasis=auxbasis)
        if max_memory is not None:
            calc.max_memory = max_memory
        self.mf, self.method, self.tol = mf, method, tol
        self.frozen, self.auxbasis, self.cd_tol = calc.frozen, auxbasis, calc.cd_tol
        self.max_cycle, self.max_space = max_cycle, max_space
        self.restricted, self.log = calc.restricted, logger.new_logger(mf)
        f = self._move(calc.build(), device)
        if min(sum(f.nocc), sum(len(e)-n for e, n in zip(f.eps, f.nocc))) == 0:
            raise ValueError('no active occupied or no active virtual orbitals')
        xp = self.xp = f.xp
        self.backend = 'cpu' if xp is np else 'gpu'
        if batch is None:
            batch = 1e9 if xp is np else 8e9
        self._check_memory(f, calc.max_memory, batch)
        self.factors = f
        self.eq = Equations(f, triples=method == 'cc3', batch=batch)
        self.space = _Space(self.eq)
        self._coefficients(calc)
        self._ground()
        self.lam = None
        self._minus = ()

    @staticmethod
    def _move(f, device):
        if device == 'gpu' and f.xp is np:
            import cupy
            return ct.Factors([cupy.asarray(e) for e in f.eps],
                              [cupy.asarray(b) for b in f.B], f.nocc)
        if device == 'cpu' and f.xp is not np:
            return ct.Factors([host(e) for e in f.eps], [host(b) for b in f.B], f.nocc)
        return f

    def _check_memory(self, f, max_memory, batch):
        two = 2 if f.restricted else 1
        o = np.array(f.nocc*two, float)
        v = np.array([len(e) for e in f.eps]*two)-o
        no, nv, naux = o.sum(), v.sum(), f.B[0].shape[2]
        pairs = [(0, 0), (0, 1)] if f.restricted else [(0, 0), (0, 1), (1, 1)]
        size = 2*sum((v[s]*v[t])**2 for s, t in pairs)/(2 if f.restricted else 1)
        size += 4*nv**2*naux+(8*no*nv**3+30*(no*nv)**2)
        size += 2*(self.max_space+3)*(no*nv)**2
        self.triples_bytes = 0.
        if self.method == 'cc3':
            cubes = [o[s]*(o[s]-1)*(o[s]-2)/6*v[s]**3 for s in (0, 1)]
            cubes += [o[s]*(o[s]-1)/2*o[1-s]*v[s]**2*v[1-s] for s in (0, 1)]
            self.triples_bytes = 8*(cubes[0]+cubes[2] if f.restricted else sum(cubes))
        self.max_memory = max_memory
        self.estimate = dict(energies_gb=float(8*size+self.triples_bytes+batch)*1e-9,
                             stored_triples_gb=float(self.triples_bytes)*1e-9)
        self._room(8*size+self.triples_bytes+batch, 'CC3 response')

    def _room(self, need, what):
        free = ct._free(self.xp, self.max_memory)
        if need > free:
            raise MemoryError(f'{what} needs about {need*1e-9:.1f} GB, '
                              f'{free*1e-9:.1f} GB are available')

    def _coefficients(self, calc):
        """Dipole integrals over the active orbitals, in spin blocks."""
        from pyscf import cc
        mf, mol = self.mf, self.mf.mol
        mask = cc.CCSD(calc._cpu_mf(), frozen=calc.frozen).get_frozen_mask()
        self.active = [np.asarray(mask)] if self.restricted else list(map(np.asarray, mask))
        c = host(mf.mo_coeff)
        self._mo = ([c[:, mask]]*2 if self.restricted
                    else [x[:, m] for x, m in zip(c, mask)])
        with mol.with_common_orig((0., 0., 0.)):
            ao = mol.intor('int1e_r')
        dm = host(mf.make_rdm1())
        dm = dm.sum(axis=0) if dm.ndim == 3 else dm
        self.scf_dipole = mol.atom_charges() @ mol.atom_coords()-np.einsum('xij,ij->x', ao, dm)
        self.fields = [self.field(x) for x in ao]

    def field(self, ao):
        """Spin-orbital blocks of a real one-electron AO operator."""
        eq, xp = self.eq, self.xp
        sizes = dict(oo=(eq.no, eq.no), ov=(eq.no, eq.nv), vo=(eq.no, eq.nv), vv=(eq.nv, eq.nv))
        out = {k: xp.zeros(s) for k, s in sizes.items()}
        for c, n, o, v in zip(self._mo, self.factors.nocc*2, eq.occ, eq.vir):
            x = xp.asarray(c.T @ ao @ c)
            out['oo'][o, o], out['ov'][o, v] = x[:n, :n], x[:n, n:]
            out['vo'][o, v], out['vv'][v, v] = x[n:, :n].T, x[n:, n:]
        return out

    # ------------------------------------------------------------- ground
    def _ground(self):
        """Amplitudes by DIIS until the residual norm is below tol/100."""
        eq, s, xp = self.eq, self.space, self.xp
        t = xp.zeros(s.diag.size)
        old, step, target = [], [], max(1e-11, .01*self.tol)
        for self.cycles in range(1, self.max_cycle+1):
            eq.set_ground(*s.unpack(t))
            self.e_corr, r1, r2 = eq.residual()
            r = s.pack((r1, r2))
            self.amplitude_residual = float(xp.linalg.norm(r))
            self.log.info('%s cycle %2d  E_corr = %.12f  |R| = %.2e', self.method,
                          self.cycles, self.e_corr, self.amplitude_residual)
            if not np.isfinite(self.amplitude_residual) or self.amplitude_residual > 1e3:
                break
            if self.amplitude_residual < target:
                self.e_tot = float(self.mf.e_tot)+self.e_corr
                return
            d = -r/s.diag
            old, step = [*old[-7:], t+d], [*step[-7:], d]
            m = len(old)
            a = np.zeros((m+1, m+1))
            e = xp.stack(step)
            g = host(e @ e.T)
            a[:m, :m], a[m, :m], a[:m, m] = g/max(g[-1, -1], 1e-300), 1., 1.
            c = np.linalg.lstsq(a, np.eye(m+1)[m], rcond=1e-15)[0][:m]
            t = s.clean(sum(float(x)*y for x, y in zip(c, old)))
        raise RuntimeError(f'{self.method.upper()} amplitudes did not converge')

    def _right(self, freq, parity=1, shift=True):
        """v -> J(freq) v, minus freq v with ``shift``."""
        s = self.space

        def action(v):
            _, r1, r2 = self.eq.first(freq, s.unpack(v), None, parity)
            r = s.pack((r1, r2))
            return r-freq*v if shift else r
        return action

    def _left(self, freq, parity=1):
        s = self.space
        return lambda v: s.pack(self.eq.transpose(freq, s.unpack(v), parity))

    def _spin(self, parity):
        return self.space if parity > 0 else _Space(self.eq, parity)

    def _solve(self, action, b, shift, guess=()):
        return _linear(self.space, action, b, shift, self.tol, self.max_space,
                       self.max_cycle, guess)

    def solve_lambda(self):
        """Ground-state multipliers: L J(0) = -dE/dt."""
        if self.lam is None:
            s = self.space
            zero = s.unpack(self.xp.zeros(s.diag.size))
            b = -s.pack(self.eq.transpose(0., zero, energy=True))
            x, self.adjoint_residual = self._solve(self._left(0.), b[None], 0.)
            self.lam = s.unpack(x[0])
        return self.lam

    def expectation(self, field):
        """Lagrangian derivative for a one-electron field, without the SCF part."""
        e, r1, r2 = self.eq.first(0., None, field)
        l1, l2 = self.solve_lambda()
        return float(e+(l1*r1).sum()+.25*(l2*r2).sum())

    @property
    def dipole(self):
        """Dipole moment with fixed Hartree-Fock orbitals (atomic units)."""
        return self.scf_dipole-np.array([self.expectation(x) for x in self.fields])

    # ----------------------------------------------------- polarizability
    def amplitude_response(self, freq, fields=None, guess=()):
        """First-order amplitudes of a field at ``freq``, one row per field."""
        s, rows = self.space, []
        fields = self.fields if fields is None else fields
        for x in fields:
            _, r1, r2 = self.eq.first(freq, None, x)
            rows.append(s.pack((r1, r2)))
        return self._solve(self._right(freq), -self.xp.stack(rows), freq, guess)

    def _one(self, z):
        z = z if z.imag else z.real
        s, left = self.space, self.solve_lambda()
        self._room((6 if z else 3)*self.triples_bytes*(2 if z.imag else 1),
                   'The stored triples response')
        plus, error = self.amplitude_response(z)
        if not z:
            minus = plus
        elif z.real:
            minus, e = self.amplitude_response(-z)
            error = max(error, e)
        else:
            minus = plus.conj()

        def legs(w, vectors):
            return [self.eq.leg(w, s.unpack(v), x) for v, x in zip(vectors, self.fields)]
        right = legs(z, plus)
        a = np.array([self.eq.second(left, x, right) for x in
                      (right if not z else legs(-z, minus))])
        return -.5*(a+a.T), error

    def polarizability(self, freq=0.):
        """Dipole polarizability at omega + i gamma (hartree), or at a list of them."""
        return response(freq, self._one, adjoint_residual=self._adjoint(),
                        amplitude_residual=self.amplitude_residual, backend=self.backend,
                        method=self.method,
                        definition='fixed-orbital CC linear response')

    def _adjoint(self):
        self.solve_lambda()
        return self.adjoint_residual

    # ---------------------------------------------------- excited states
    def _guess(self, n, parity):
        """Lowest CIS vectors (or orbital pairs) as unit vectors in singles."""
        eq, xp = self.eq, self.xp
        index = np.argwhere(host(eq.m1))
        if self.restricted:
            index = index[index[:, 0] < eq.no//2]
        i, a = index.T
        d = host(eq.d1)[i, a]
        if len(d) <= 4000:
            b = self.factors.B
            if self.restricted:
                no = eq.no//2
                x = host(b[0])
                h = np.diag(d)-np.einsum('ijP,abP->iajb', x[:no, :no], x[no:, no:],
                                         optimize=True).reshape(len(d), -1)
                if parity > 0:
                    y = x[:no, no:].reshape(len(d), -1)
                    h += 2*y @ y.T
            else:
                h = np.diag(d)
                start = 0
                y = []
                for x, no in zip(map(host, b), self.factors.nocc):
                    m = no*(len(x)-no)
                    h[start:start+m, start:start+m] -= np.einsum(
                        'ijP,abP->iajb', x[:no, :no], x[no:, no:], optimize=True).reshape(m, m)
                    y.append(x[:no, no:].reshape(m, x.shape[2]))
                    start += m
                y = np.vstack(y)
                h += y @ y.T
            _, c = np.linalg.eigh(h)
        else:
            c = np.eye(len(d))[:, np.argsort(d, kind='stable')[:n]]
        out = []
        for col in c.T[:n]:
            r = np.zeros(eq.d1.shape)
            r[i, a] = col
            r = xp.asarray(r)
            if self.restricted:
                r = (r+parity*eq.flip(r))/2**.5
            out.append(self.space.pack((r, xp.zeros(eq.d2.shape))))
        return out

    def _ccsd_roots(self, n, parity, extra):
        """Starting vectors: the Jacobian without the triples."""
        triples, eq = self.eq.triples, self.eq
        guess = self._guess(n+extra, parity)
        if triples is not None:
            quiet = dict(r1=None, r2=None)
            keep, triples.get = triples.get, lambda part: quiet
            eq.program.clear_parts()
        try:
            size = n+extra

            def pick(e, c, v):
                k = np.nonzero(_real(e))[0]
                return k[np.argsort(e[k].real)][:size]
            # Converge further roots until the last degenerate group is complete.
            for m in range(n, size+1):
                e, guess, _ = _eigen(
                    self._spin(parity), self._right(0., parity, False), guess, pick, m,
                    1e-5 if triples is not None else self.etol,
                    max(self.max_space, 3*size), self.max_cycle)
                if m == len(e) or e[m]-e[n-1] > 1e-3:
                    break
            keep_roots = [k for k in range(m) if k < n or e[k]-e[n-1] < 1e-5]
            return e[keep_roots], guess[self.xp.asarray(keep_roots)]
        finally:
            if triples is not None:
                triples.get = keep
                eq.program.clear_parts()

    def _follow(self, make, refs, omega, tol, parity):
        """Eigenvectors of make(omega) with the largest projection on refs."""
        xp, n = self.xp, len(refs)
        q = xp.linalg.qr(refs.T)[0].T

        def pick(e, c, v):
            p = host(q @ v.T) @ c
            score = np.where(_real(e), np.linalg.norm(p, axis=0)/np.linalg.norm(c, axis=0), -1)
            k = np.argsort(-score, kind='stable')[:n]
            return k[score[k] > 0]
        return _eigen(self._spin(parity), make(omega), list(refs), pick, n, tol,
                      self.max_space, self.max_cycle)

    def _refine(self, omega, refs, parity):
        """Solve J(omega) r = omega r for a group of (near-)degenerate states."""
        points = []
        for _ in range(20):
            tol = self.etol if len(points) > 1 else max(self.etol, 1e-5)
            e, x, res = self._follow(lambda w: self._right(w, parity, False), refs, omega, tol,
                                       parity)
            if np.ptp(e) > 1e-6:
                k = np.argsort(e)
                cut = np.nonzero(np.diff(e[k]) > 1e-6)[0]+1
                return [g for part in np.split(k, cut)
                        for g in self._refine(float(e[part].mean()), x[self.xp.asarray(part)],
                                              parity)]
            f = float(e.mean())-omega
            refs = x
            if abs(f) < self.etol and res <= 2*self.etol:
                return [(omega, x)]
            # The eigenvalue depends weakly on omega: secant steps.
            points.append((omega, f))
            slope = -1.
            if len(points) > 1 and points[-1][0] != points[-2][0]:
                slope = (points[-1][1]-points[-2][1])/(points[-1][0]-points[-2][0])
                if not -2 < slope < -.5:
                    slope = -1.
            omega -= f/slope
        raise RuntimeError('the frequency of a CC3 state did not converge')

    def _states(self, n, parity, strengths, tol, extra):
        _positive(nroots=n)
        pairs = int(host(self.eq.m1).sum())//(2 if self.restricted else 1)
        if n > pairs:
            raise ValueError(f'at most {pairs} states can be requested')
        extra = min(extra, pairs-n)
        self.etol = tol
        omega, x = self._ccsd_roots(n, parity, extra)
        n = len(omega)
        groups, start = [], 0
        for m in range(1, n+1):
            if m == n or omega[m]-omega[start] > 1e-5:
                groups.append((float(omega[start:m].mean()), x[start:m]))
                start = m
        start_energy = omega
        if self.method == 'cc3':
            groups = [g for w, v in groups for g in self._refine(w, v, parity)]
        groups.sort(key=lambda g: g[0])
        kept = []
        for w, v in groups:
            for w0, v0 in kept:
                if abs(w-w0) < 1e-6 and float(abs(v @ v0.T).max()) > .9:
                    raise RuntimeError('two states converged to the same root, ask for more roots')
            kept.append((w, v))
        out = dict(energy=[], single_weight=[], right=[], multiplicity=[])
        residues, f = [], []
        for w, v in groups:
            out['energy'].append(w)
            out['multiplicity'].append(len(v))
            out['single_weight'].append(float((v[:, :self.space.n1]**2).sum())/len(v))
            out['right'].append(v)
            if strengths:
                s = self._residue(w, v, parity)
                residues.append(s)
                f.append(2/3*w*np.trace(s))
        out = {k: v if k == 'right' else np.array(v) for k, v in out.items()}
        out['ccsd_energy' if self.method == 'cc3' else 'start_energy'] = start_energy
        if strengths:
            out.update(residue=np.array(residues), oscillator_strength=np.array(f))
        return out

    def left_vectors(self, omega, right, parity=1):
        """Left eigenvectors and the overlap matrix with the right ones."""
        _, left, _ = self._follow(lambda w: self._left(w, parity), right, omega, self.etol,
                                  parity)
        s = self.space
        n = host(left @ right.T)
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                n[i, j] += self.eq.triples_overlap(omega, s.unpack(a), s.unpack(b), parity)
        return left, n

    def _residue(self, omega, right, parity):
        """Residue of 1/(omega_n - z) in the polarizability, summed over a group."""
        if parity < 0:
            return np.zeros((3, 3))
        s, eq = self.space, self.eq
        left, n = self.left_vectors(omega, right, parity)
        if np.linalg.cond(n) > 1e8:
            raise RuntimeError('left and right eigenvectors are nearly orthogonal')
        up = np.empty((len(left), 3))
        for k, x in enumerate(self.fields):
            _, r1, r2 = eq.first(omega, None, x)
            up[:, k] = host(left @ s.pack((r1, r2)))
        # The response at the last pole starts the iterations for this one.
        self._room((1+len(right))*self.triples_bytes, 'The stored triples response')
        minus = self._minus = self.amplitude_response(-omega, guess=self._minus)[0]
        legs = [eq.leg(omega, s.unpack(r)) for r in right]
        lam = self.solve_lambda()
        down = np.array([eq.second(lam, eq.leg(-omega, s.unpack(v), x), legs)
                         for v, x in zip(minus, self.fields)]).real
        a = down @ np.linalg.solve(n, up)
        return .5*(a+a.T)

    def singlets(self, nroots=3, *, strengths=True, tol=1e-7, extra=3):
        """Lowest singlets of a closed shell with residues and oscillator strengths.

        A degenerate group is completed with up to ``extra`` further states.
        """
        if not self.restricted:
            raise ValueError('singlets and triplets need an RHF reference, use states()')
        return self._states(nroots, 1, strengths, tol, extra)

    def triplets(self, nroots=3, *, tol=1e-7, extra=3):
        """Lowest triplets (M_S = 0) of a closed shell."""
        if not self.restricted:
            raise ValueError('singlets and triplets need an RHF reference, use states()')
        return self._states(nroots, -1, False, tol, extra)

    def states(self, nroots=3, *, strengths=True, tol=1e-7, extra=3):
        """Lowest spin-conserving states of a UHF reference."""
        if self.restricted:
            raise ValueError('use singlets() or triplets() for an RHF reference')
        return self._states(nroots, 1, strengths, tol, extra)


def polarizability(mf, freq=0., method='cc3', **kw):
    """CC3 (or CCSD) polarizability of a converged RHF or UHF reference."""
    return CC3(mf, method, **kw).polarizability(freq)
