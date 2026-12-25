"""Trust-region augmented-Hessian SCF and orbital constraints.

``kernel(mf)`` minimises the energy of a real molecular RHF, UHF, ROHF, RKS,
UKS or ROKS determinant (PySCF or GPU4PySCF) in the orbital rotations at fixed
occupation numbers. Every accepted step lowers the energy, down to the
rounding noise. The last step computes the lowest eigenvalues of the internal
orbital Hessian and leaves saddle points. ``start='auto'`` runs the native
DIIS first and takes over when the gradient stagnates.

    from electrolites import trah
    result = trah.kernel(mf)                       # from the initial guess
    result = trah.kernel(mf, start='auto')         # DIIS, then TRAH
    result = trah.kernel(mf, mo_coeff=c, mo_occ=o, frozen=[0, 1])

Equations, options and tests: docs/M1_TRAH_SCF.md.
"""
from numbers import Integral, Real

import numpy as np

from ._population import array_module, host
from .scf_recovery import _temporary, strict_builds

__all__ = ['kernel', 'gradient_hessian', 'intervals', 'stagnated']

#: eigenvalues of d2E/dx2 below this value count as unstable (as in PySCF)
UNSTABLE = -1e-5
_SHIFT = 1e-6        # smallest level shift of a step (flat directions)
_FLOOR = .1          # smallest diagonal of the preconditioner (Eh)


# ------------------------------------------------------------------ input
def intervals(values):
    """Orbital indices of inclusive intervals: [0, 1, 4, 4] -> [0, 1, 4]."""
    values = list(values)
    if len(values) % 2 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise ValueError('intervals need pairs of integers')
    out = []
    for lo, hi in zip(values[::2], values[1::2]):
        if not 0 <= lo <= hi:
            raise ValueError(f'invalid interval {lo}, {hi}')
        out.extend(range(lo, hi+1))
    return sorted(set(out))


def _indices(orbitals, nmo):
    out = np.asarray(orbitals)
    if out.size == 0:
        return np.zeros(0, int)
    if out.ndim != 1 or out.dtype.kind not in 'iu' or out.min() < 0 or out.max() >= nmo:
        raise ValueError(f'frozen orbitals must be integers in 0..{nmo-1}')
    return np.unique(out)


def _free(frozen, window, nset, nmo):
    """Boolean free[set, orbital]. A pair (alpha, beta) of lists is for UHF."""
    free = np.ones((nset, nmo), bool)
    if window is not None:
        if (len(window) != 2 or any(isinstance(k, bool) or not isinstance(k, Integral) for k in window)
                or not 0 <= window[0] <= window[1] < nmo):
            raise ValueError('window needs (first, last) orbital indices')
        free[:, :window[0]] = free[:, window[1]+1:] = False
    if frozen is not None:
        nested = len(frozen) > 0 and all(isinstance(f, (list, tuple, range, np.ndarray)) for f in frozen)
        if nested and (nset != 2 or len(frozen) != 2):
            raise ValueError('separate alpha and beta frozen lists need a UHF/UKS reference')
        for s, part in enumerate(frozen if nested else [frozen]*nset):
            free[s, _indices(part, nmo)] = False
    return free


def _check(mf):
    mol = getattr(mf, 'mol', None)
    if (mol is None or hasattr(mol, 'lattice_vectors') or not hasattr(mf, 'gen_response')
            or not (mf.istype('RHF') or mf.istype('UHF') or mf.istype('ROHF'))
            or mf.istype('GHF') or hasattr(mf, '_scf')):
        raise ValueError('TRAH needs a molecular RHF, UHF, ROHF, RKS, UKS or ROKS object')
    if getattr(mol, 'symmetry', False):
        raise ValueError('build the molecule with symmetry=False')
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None and (solvent.frozen or not hasattr(solvent, '_B_dot_x')):
        raise ValueError('the solvent model must be relaxed and have a linear response')


# --------------------------------------------------- energy and derivatives
class _Point:
    """Energy, gradient and Hessian products at one set of orbitals.

    ``c`` holds one orbital set (restricted) or two. ``g`` and the Hessian
    follow PySCF's orbital-gradient convention, E = E0 + 2 (g.x + x.H.x/2).
    """

    def __init__(self, model, c):
        self.model, self.c = model, c
        m, mf, xp = model, model.mf, model.xp
        dm = mf.make_rdm1(m.native(c), m.native(m.occ))
        v = mf.get_veff(mf.mol, dm)
        self.energy = float(mf.energy_tot(dm, m.h1e, v))
        f = mf.get_fock(m.h1e, m.s1e, v, dm)
        fao = (f.focka, f.fockb) if m.rohf else ([f] if len(m.channels) == 1 else f)
        self.fock = [c[s].T @ xp.asarray(a) @ c[s] for (s, _), a in zip(m.channels, fao)]
        self.g = -m.pack([[n[:, None]*f - f*n for (t, n), f in zip(m.channels, self.fock) if t == s]
                          for s in range(m.nset)])
        self.norm = float(xp.linalg.norm(self.g))
        self._response = None

    def canonical(self):
        """Diagonalise the mean Fock within equally occupied free orbitals."""
        m, xp = self.model, self.model.xp
        turn = []
        for s in range(m.nset):
            focks = [f for (t, _), f in zip(m.channels, self.fock) if t == s]
            mean = sum(focks) / len(focks)
            u = xp.eye(len(mean))
            for n in np.unique(m.occ_host[s]):
                i = xp.asarray(np.flatnonzero((m.occ_host[s] == n) & m.free[s]))
                if i.size:
                    u[i[:, None], i] = xp.linalg.eigh(mean[i[:, None], i])[1]
            turn.append(u)
        self.c = [c @ u for c, u in zip(self.c, turn)]
        self.fock = [turn[s].T @ f @ turn[s] for (s, _), f in zip(m.channels, self.fock)]
        self.g = m.turn(self.g[None], turn)[0]
        return turn

    def diagonal(self):
        """One-electron (Fock) part of the Hessian diagonal."""
        m = self.model
        out = []
        for s in range(m.nset):
            h = 0
            for (t, n), f in zip(m.channels, self.fock):
                if t == s:
                    e = f.diagonal()
                    h = h + (n - n[:, None]) * (e[:, None] - e)
            out.append([h])
        return m.pack(out)

    def product(self, x):
        """Exact Hessian times the rows of ``x``, also off stationarity."""
        m, xp = self.model, self.model.xp
        if self._response is None:
            self._response = m.response(self.c)
        kappa = m.unpack(x)
        delta = [kappa[s]*n - n[:, None]*kappa[s] for s, n in m.channels]
        dm = xp.stack([self.c[s] @ d @ self.c[s].T for (s, _), d in zip(m.channels, delta)])
        v = self._response(dm)
        parts = [[] for _ in range(m.nset)]
        for (s, n), f, d, w in zip(m.channels, self.fock, delta, v):
            a = f @ kappa[s]
            a = .5*(a + a.transpose(0, 2, 1)) + self.c[s].T @ w @ self.c[s]
            b = .5*(d @ f)
            parts[s].append(n[:, None]*a - a*n + b - b.transpose(0, 2, 1))
        return -m.pack(parts)


class _Model:
    """Occupations, constraints and backend of one SCF problem."""

    def __init__(self, mf, mo_coeff, mo_occ, frozen=None, window=None):
        self.mf = mf
        xp = self.xp = array_module(mo_coeff[0])
        c, occ = xp.asarray(mo_coeff), host(mo_occ).astype(float)
        self.rohf = mf.istype('ROHF')
        self.uhf = not self.rohf and mf.istype('UHF')
        self.nset = 2 if self.uhf else 1
        if c.dtype.kind == 'c':
            raise ValueError('TRAH needs real orbitals')
        if c.ndim != self.nset+1 or occ.shape != c.shape[:-2] + c.shape[-1:]:
            raise ValueError('orbital coefficients and occupations do not match the reference')
        allowed = [0., 1.] if self.uhf else [0., 1., 2.] if self.rohf else [0., 2.]
        if not np.isin(occ, allowed).all():
            raise ValueError('TRAH needs integer occupation numbers')
        nelec = np.array(mf.mol.nelec)
        found = occ.sum(axis=1) if self.uhf else np.array([(occ > 0).sum(), (occ > 1).sum()])
        if not np.array_equal(found, nelec):
            raise ValueError('the occupations do not match charge and spin')
        self.nmo = c.shape[-1]
        self.occ_host = occ.reshape(self.nset, -1)
        self.occ = [xp.asarray(o) for o in self.occ_host]
        if self.rohf:
            self.channels = [(0, xp.asarray((occ > t)*1.)) for t in (0, 1)]
        else:
            self.channels = [(s, o) for s, o in enumerate(self.occ)]
        self.h1e, self.s1e = xp.asarray(mf.get_hcore()), xp.asarray(mf.get_ovlp())
        self.start = [c] if self.nset == 1 else [c[0], c[1]]
        for i, a in enumerate(self.start):
            metric = a.T @ self.s1e @ a
            if float(abs(metric - xp.eye(self.nmo)).max()) > 1e-6:
                raise ValueError('the starting orbitals are not orthonormal')
            self.start[i] = a @ (1.5*xp.eye(self.nmo) - .5*metric)
        self.free = _free(frozen, window, self.nset, self.nmo)
        self.constrained = not self.free.all()
        self.pairs = []
        for o, f in zip(self.occ_host, self.free):
            p, q = np.nonzero((o[:, None] < o) & f[:, None] & f)
            self.pairs.append((xp.asarray(p), xp.asarray(q)))
        self.sizes = [len(p) for p, _ in self.pairs]
        self.size = sum(self.sizes)

    def native(self, sets):
        return self.xp.stack(sets) if self.nset == 2 else sets[0]

    def pack(self, parts):
        """Sum the channels of each orbital set and take the rotation pairs."""
        return self.xp.concatenate([sum(a)[..., p, q] for a, (p, q) in zip(parts, self.pairs)], axis=-1)

    def unpack(self, x):
        out, start = [], 0
        for (p, q), n in zip(self.pairs, self.sizes):
            k = self.xp.zeros((len(x), self.nmo, self.nmo))
            k[:, p, q] = x[:, start:start+n]
            out.append(k - k.transpose(0, 2, 1))
            start += n
        return out

    def turn(self, x, u):
        return self.pack([[t.T @ k @ t] for k, t in zip(self.unpack(x), u)])

    def rotate(self, c, x):
        """C (1 - K/2)^-1 (1 + K/2), equal to C exp(K) through second order."""
        xp, out = self.xp, []
        for a, k in zip(c, self.unpack(x[None])):
            one = xp.eye(self.nmo)
            b = a @ xp.linalg.solve(one - .5*k[0], one + .5*k[0])
            b = b @ (1.5*one - .5*(b.T @ self.s1e @ b))       # remove rounding drift
            out.append(b)
        return out

    def response(self, c):
        """Induced potential of a stack [channel, vector] of densities."""
        mf, xp = self.mf, self.xp
        solvent = getattr(mf, 'with_solvent', None)
        gas = mf if solvent is None else mf.undo_solvent()
        options = dict(hermi=1, with_nlc=hasattr(mf, 'xc') and bool(mf.do_nlc()))
        if len(self.channels) == 1:
            vind = gas.gen_response(c[0], self.occ[0], singlet=None, **options)
        else:
            both = xp.stack([c[s] for s, _ in self.channels])
            vind = gas.gen_response(both, xp.stack([n for _, n in self.channels]), **options)

        def apply(dm):
            v = xp.asarray(vind(dm[0] if len(dm) == 1 else dm)).reshape(dm.shape)
            if solvent is not None:
                # PySCF adds separate spin potentials here for ROHF. The
                # reaction field belongs to the total density.
                v = v + xp.asarray(solvent._B_dot_x(dm.sum(axis=0))).reshape(dm.shape[1:])
            return v
        return apply


def gradient_hessian(mf, mo_coeff=None, mo_occ=None, frozen=None, window=None):
    """Return (E, g, product, rotate) at the given orbitals.

    ``g`` and ``product(x)`` (rows of ``x``) use E = E0 + 2 g.x + x.H.x.
    ``rotate(x)`` gives the rotated orbital coefficients.
    """
    _check(mf)
    m = _Model(mf, mf.mo_coeff if mo_coeff is None else mo_coeff,
               mf.mo_occ if mo_occ is None else mo_occ, frozen, window)
    p = _Point(m, m.start)
    return p.energy, p.g, p.product, lambda x: m.native(m.rotate(p.c, m.xp.asarray(x)))


# ------------------------------------------------------ reduced subproblem
def _restricted_step(h, g, radius):
    """Minimise g.x + x.h.x/2 for |x| <= radius. Returns x and the shift mu.

    x solves (h - mu) x = -g with mu below 0 and below the lowest eigenvalue.
    For mu < 0 this is the lowest eigenvector (1, a x) of the augmented matrix
    [[0, a g], [a g, h]] with a = sqrt(mu / g.x).
    """
    w, u = np.linalg.eigh(.5*(h + h.T))
    b = u.T @ g
    top = min(w[0], 0.)

    def step(t):
        return -b / (w - top + t)

    scale = max(1., abs(w).max())
    small = max(_SHIFT, 1e-13*scale)
    x = step(small)
    if np.linalg.norm(x) > radius:
        lo, hi = small, small + np.linalg.norm(g)/radius
        for _ in range(200):
            mid = np.sqrt(lo*hi)
            if np.linalg.norm(step(mid)) > radius:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-12*hi:
                break
        return u @ step(hi), top - hi
    if w[0] < 0:
        # The gradient has no component on the lowest mode. Follow it.
        x[0] += np.copysign(np.sqrt(radius**2 - x @ x + x[0]**2) - abs(x[0]), -b[0])
    return u @ x, top - small


class _Space:
    """Orthonormal trial vectors, their Hessian products and expansions."""

    def __init__(self, point, soft):
        self.point, self.xp = point, point.model.xp
        self.diagonal = point.diagonal()
        self.soft = soft
        self.v = self.hv = self.xp.zeros((0, point.model.size))
        self.products = 0

    def add(self, x):
        xp, new = self.xp, []
        for a in x:
            norm = float(xp.linalg.norm(a))
            if not np.isfinite(norm) or norm == 0:
                continue
            a = a / norm
            for _ in range(2):
                a = a - (self.v @ a) @ self.v
                for b in new:
                    a = a - (b @ a)*b
            norm = float(xp.linalg.norm(a))
            if norm > 1e-8:
                a = a / norm
                a = a - (self.v @ a) @ self.v
                new.append(a / xp.linalg.norm(a))
        if not new or len(self.v) + len(new) > self.point.model.size:
            new = new[:self.point.model.size - len(self.v)]
        if not new:
            return False
        new = xp.stack(new)
        self.hv = xp.concatenate([self.hv, self.point.product(new)])
        self.v = xp.concatenate([self.v, new])
        self.products += len(new)
        return True

    def reduced(self):
        return host(self.v @ self.hv.T), host(self.v @ self.point.g)

    def precondition(self, r, shift):
        """Shifted diagonal with a floor, exact on the recycled soft modes."""
        def diagonal(a):
            return a / self.xp.maximum(self.diagonal - shift, _FLOOR)
        if self.soft is None:
            return diagonal(r)
        y, theta = self.soft
        inside = r @ y.T
        out = diagonal(r - inside @ y)
        out = out - (out @ y.T) @ y
        return out + (inside / self.xp.asarray(np.maximum(theta - shift, .01))) @ y

    def seed(self, count, rng, noise):
        """Lowest-diagonal pairs with a little noise to leave symmetric saddles."""
        xp, n = self.xp, self.point.model.size
        order = host(xp.argsort(self.diagonal)[:min(count, n)])
        start = xp.zeros((len(order), n))
        start[xp.arange(len(order)), xp.asarray(order)] = 1.
        if noise:
            damp = xp.maximum(self.diagonal, _FLOOR)
            start += noise * xp.asarray(rng.uniform(-1, 1, start.shape)) * _FLOOR/damp
        return start

    def ritz(self, count):
        h, _ = self.reduced()
        w, u = np.linalg.eigh(.5*(h + h.T))
        u = self.xp.asarray(u[:, :count].T)
        return w[:count], u @ self.v, u @ self.hv

    def step(self, radius, tol, limit):
        """Davidson micro-iterations for the restricted step."""
        while True:
            h, g = self.reduced()
            y, mu = _restricted_step(h, g, radius)
            c = self.xp.asarray(y)
            x = c @ self.v
            r = self.point.g + c @ self.hv - mu*x
            residual = float(self.xp.linalg.norm(r))
            if (residual <= tol or len(self.v) >= limit
                    or not self.add(self.precondition(r, mu)[None])):
                break
        return x, mu, 2.*float(g @ y + .5*y @ h @ y), residual

    def lowest(self, nroots, tol, limit):
        """Lowest eigenvalues of d2E/dx2 with residuals and the first vector.

        A value closer to the stability threshold than its residual is refined.
        """
        nroots = min(nroots, self.point.model.size)
        while True:
            w, y, hy = self.ritz(nroots)
            r = hy - self.xp.asarray(w)[:, None]*y
            norm = 2*host(self.xp.linalg.norm(r, axis=1))
            need = norm > tol
            need[0] |= norm[0] > 1e-7 and abs(2*w[0] - UNSTABLE) <= norm[0]
            done = len(w) == nroots and not need.any()
            if done or len(self.v) >= limit:
                break
            new = self.xp.stack([self.precondition(r[i], w[i]) for i in np.flatnonzero(need)])
            if not self.add(new):
                break
        resolved = bool(norm[0] <= tol and (norm[0] <= 1e-7 or abs(2*w[0] - UNSTABLE) > norm[0]))
        return 2*w, norm, resolved


# ---------------------------------------------------------------- driver
def stagnated(gradients, window=10, factor=1.125):
    """True if the fitted mean reduction of |g| per cycle is below ``factor``."""
    if len(gradients) < window:
        return False
    y = np.log(np.maximum(np.asarray(gradients[-window:], float), 1e-300))
    if not np.isfinite(y).all():
        return True
    return bool(np.exp(-np.polyfit(np.arange(window), y, 1)[0]) < factor)


class _Switch(Exception):
    pass


def _diis(mf, dm0, first, window, factor):
    """Native SCF until convergence or stagnation. Returns orbitals and a log."""
    previous, seen = mf.callback, dict(energy=np.inf, gradients=[], reason='converged')

    def callback(env):
        if previous is not None:
            previous(env)
        energy = float(env['e_tot'])
        seen['gradients'].append(float(env['norm_gorb']))
        if energy < seen['energy']:
            seen.update(energy=energy, c=env['mo_coeff'], occ=env['mo_occ'])
        near = env['norm_gorb'] < env['conv_tol_grad'] and abs(energy - env['last_hf_e']) < env['conv_tol']
        if not near and len(seen['gradients']) >= first and stagnated(seen['gradients'], window, factor):
            seen['reason'] = 'stagnation'
            raise _Switch

    with _temporary(mf, callback=callback):
        try:
            mf.kernel(dm0=dm0)
        except _Switch:
            mf.converged = False
    if mf.converged:
        seen.update(c=mf.mo_coeff, occ=mf.mo_occ)
    elif seen['reason'] == 'converged':
        seen['reason'] = 'cycle_limit'
    if 'c' not in seen:
        raise RuntimeError('the first-order SCF gave no finite energy')
    return seen


def _guess(mf, dm0):
    dm = mf.get_init_guess(mf.mol, mf.init_guess) if dm0 is None else dm0
    h, s = mf.get_hcore(), mf.get_ovlp()
    dm = array_module(s).asarray(dm)              # GPU4PySCF ROHF guesses are on the host
    f = mf.get_fock(h, s, mf.get_veff(mf.mol, dm), dm)
    extra = {}
    if hasattr(s, '__cuda_array_interface__'):
        from gpu4pyscf.lib import logger
        extra['x'] = mf.check_linear_dependency(s, logger.new_logger(mf))
    e, c = mf.eig(f, s, **extra)
    return c, mf.get_occ(e, c)


def _finish(model, point, converged):
    """Store the solution on the mean field, with orbital expectation energies."""
    m, mf, xp = model, model.mf, model.xp
    energy = []
    for s in range(m.nset):
        d = [f.diagonal() for (t, _), f in zip(m.channels, point.fock) if t == s]
        energy.append(sum(d) / len(d))
    mo_energy = m.native(energy)
    if m.rohf:
        if xp is np:
            from pyscf.lib import tag_array
        else:
            from gpu4pyscf.lib.cupy_helper import tag_array
        mo_energy = tag_array(mo_energy, mo_ea=point.fock[0].diagonal(), mo_eb=point.fock[1].diagonal())
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = m.native(point.c), m.native(m.occ), mo_energy
    mf.e_tot, mf.converged = point.energy, bool(converged)
    gaps = [e[host(o == 0)].min() - e[host(o > 0)].max() for e, o in zip(map(host, energy), m.occ)
            if bool((o == 0).any() and (o > 0).any())]
    return min(gaps, default=np.inf)


def kernel(mf, dm0=None, mo_coeff=None, mo_occ=None, *, start='trah', frozen=None, window=None,
           conv_tol=None, conv_tol_grad=None, max_macro=100, max_micro=32, radius=.4,
           max_radius=1., nstart=3, noise=1e-2, seed=0, check=True, nroots=3,
           auto_first=20, auto_window=10, auto_factor=1.125, callback=None):
    """Converge ``mf`` to an internally stable minimum. Returns a result dict.

    ``mo_coeff`` and ``mo_occ`` (or ``dm0``) define the start and, with
    ``frozen`` or ``window``, the orbitals that stay unchanged. ``mf`` gets the
    energy, orbitals and occupations. ``mf.converged`` is True for a converged
    gradient that is not known to be a saddle point.
    """
    _check(mf)
    if start not in ('trah', 'auto'):
        raise ValueError("start must be 'trah' or 'auto'")
    for name, value in dict(max_macro=max_macro, max_micro=max_micro, nstart=nstart, nroots=nroots,
                            auto_first=auto_first, auto_window=auto_window).items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if max_micro < nstart + 3 or auto_window < 3:
        raise ValueError('max_micro must be at least nstart + 3 and auto_window at least 3')
    conv_tol = mf.conv_tol if conv_tol is None else conv_tol
    if conv_tol_grad is None:
        conv_tol_grad = mf.conv_tol_grad if mf.conv_tol_grad is not None else conv_tol**.5
    for name, value in dict(conv_tol=conv_tol, conv_tol_grad=conv_tol_grad, radius=radius,
                            max_radius=max_radius, auto_factor=auto_factor).items():
        if not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be positive and finite')
    if noise < 0 or radius > max_radius:
        raise ValueError('noise must not be negative and radius must not exceed max_radius')
    if (mo_coeff is None) != (mo_occ is None) or (mo_coeff is not None and dm0 is not None):
        raise ValueError('give mo_coeff with mo_occ, or dm0')
    if start == 'auto' and (frozen is not None or window is not None):
        raise ValueError("orbital constraints need start='trah'")

    mf.build()
    diis = None
    if start == 'auto':
        if mo_coeff is not None:
            dm0 = mf.make_rdm1(mo_coeff, mo_occ)
        diis = _diis(mf, dm0, auto_first, auto_window, auto_factor)
        mo_coeff, mo_occ = diis['c'], diis['occ']
    with strict_builds(mf):
        if mo_coeff is None:
            mo_coeff, mo_occ = _guess(mf, dm0)
        model = _Model(mf, mo_coeff, mo_occ, frozen, window)
        result = _minimise(model, conv_tol, conv_tol_grad, max_macro, max_micro, radius, max_radius,
                           nstart, noise, np.random.default_rng(seed), check, nroots, callback)
    if diis is not None:
        result.update(diis_cycles=len(diis['gradients']), diis_reason=diis['reason'],
                      diis_energy=diis['energy'])
    return result


def _minimise(model, conv_tol, grad_tol, max_macro, max_micro, radius, max_radius, nstart, noise,
              rng, check, nroots, callback):
    xp = model.xp
    point = _Point(model, model.start)
    point.canonical()
    history, products, builds, saddles = [], 0, 1, 0
    out = dict(converged=False, stable=None, eigenvalues=None, residuals=None, status='macro_limit')
    soft = None
    # Differences of total energies below this value are rounding noise.
    floor = max(1e-10, 2e-13*abs(point.energy))
    initial = radius
    for macro in range(max_macro):
        if model.size == 0:
            out.update(converged=True, stable=True, status='converged', eigenvalues=[], residuals=[])
            break
        space = _Space(point, soft)
        trial = [space.precondition(point.g, 0.)[None]]
        if soft is None:
            trial.append(space.seed(nstart, rng, noise))
        else:
            trial.append(soft[0][:2])
        space.add(xp.concatenate(trial))
        # Loose far away, superlinear close to the solution.
        tol = max(point.norm*min(.1, point.norm**.5), .1*grad_tol)
        move = None
        accepted, retries = False, 0
        while not accepted:
            x, mu, predicted, residual = space.step(radius, tol, max_micro)
            # After a rejection the shorter step says nothing about convergence.
            if point.norm <= grad_tol and move is None and (
                    (retries == 0 and abs(predicted) <= conv_tol) or radius < 1e-5
                    or 2*space.ritz(1)[0][0] < UNSTABLE):
                out['converged'] = True
                if not check:
                    out['status'] = 'converged'
                    break
                space.add(space.seed(2*nroots, rng, noise))
                w, r, resolved = space.lowest(nroots, 1e-3, max(80, 2*max_micro))
                out.update(eigenvalues=w.tolist(), residuals=r.tolist(),
                           stable=bool(w[0] >= UNSTABLE) if resolved or w[0] < UNSTABLE else None)
                if out['stable'] is not False:
                    out['status'] = 'converged' if out['stable'] else 'stability_unresolved'
                    break
                # Saddle point: the space now holds the descent direction.
                out['converged'], out['stable'], move = False, None, 'saddle'
                saddles += 1
                radius = max(radius, .5*initial)
                continue
            new = _Point(model, model.rotate(point.c, x))
            builds += 1
            change = new.energy - point.energy
            quiet = abs(change) <= floor and abs(predicted) <= floor
            accepted = bool(np.isfinite(new.energy) and (
                (change < 0 and not quiet) or (quiet and new.norm < point.norm)))
            length = float(xp.linalg.norm(x))
            ratio = change/predicted if predicted else 0.
            history.append(dict(energy=new.energy if accepted else point.energy, trial=new.energy,
                                gradient=new.norm, step=length, shift=2*mu, ratio=ratio,
                                predicted=predicted, products=space.products, residual=residual,
                                accepted=accepted, kind=move or 'step'))
            if callback is not None:
                callback(dict(history[-1], macro=macro))
            if not accepted:
                radius = .35*length
                retries += 1
            elif not quiet:
                if ratio < .25:
                    radius = .5*length
                elif ratio > .75 and length > .9*radius:
                    radius = min(2*radius, max_radius)
            if radius < 1e-6 or (not accepted and len(history) >= 3*max_macro):
                out['status'] = 'no_descent'
                break
        products += space.products
        if not accepted:
            break
        w, y, _ = space.ritz(min(12, len(space.v)))
        turn = new.canonical()
        point, soft = new, (model.turn(y, turn), w)
    gap = _finish(model, point, out['converged'])
    out.update(e_tot=point.energy, gradient_norm=point.norm, macro=sum(h['accepted'] for h in history),
               rejected=sum(not h['accepted'] for h in history), fock_builds=builds,
               products=products, saddles=saddles, gap=gap, constrained=model.constrained,
               history=history, energy_floor=floor)
    return out
