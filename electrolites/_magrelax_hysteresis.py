"""Isothermal population dynamics during magnetic field ramps.

See docs/M3_MAGRELAX_HYSTERESIS.md for the timescale assumptions and
the restricted, optional treatment of an isolated tunneling passage.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp, xlogy

from . import aniso
from ._magrelax_kinetics import _real_array, _scalar


def _timeline(times_s, fields_t):
    t = _real_array(times_s, 'times_s')
    b = _real_array(fields_t, 'fields_t')
    if (t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0)
            or not np.isfinite(np.diff(t)).all() or b.shape != (len(t), 3)):
        raise ValueError('give increasing times and one Cartesian field per time')
    return t.copy(), b.copy()


def _probability(p, n):
    p = _real_array(p, 'initial distribution')
    if p.shape != (n,) or np.any(p < 0) or abs(p.sum()-1.) > 1.e-10:
        raise ValueError('give a normalized initial distribution')
    return p/p.sum()


def _thermal_map(generator, interval):
    """Uniformization with conservative squaring for widely separated rates."""
    scale = -np.diag(generator).min()
    eye = np.eye(len(generator))
    if not scale or not interval:
        return eye
    # Sum the Poisson series over a small interval then double it.
    # Splitting the exponent avoids an overflow in scale*interval.
    steps = max(0, int(np.ceil(np.log2(scale)+np.log2(interval)))+1)
    a, i = np.frexp(scale)
    b, j = np.frexp(interval)
    q = np.ldexp(a*b, int(i)+int(j)-steps)
    jump = eye+generator/scale
    out, term = eye.copy(), eye
    for k in range(1, 18):
        term = (jump @ term)*(q/k)
        out += term
    out /= out.sum(axis=0)
    for _ in range(steps):
        out = out @ out
        out /= out.sum(axis=0)
    return out


def _closed_classes(matrix):
    count, labels = connected_components(csr_matrix(matrix.T), connection='strong')
    groups = [labels == i for i in range(count)]
    return tuple(np.flatnonzero(g) for g in groups if not np.any(matrix[np.ix_(~g, g)]))


def _stationary(matrix):
    """Stationary vector of one irreducible stochastic block by elimination."""
    n = len(matrix)
    a = matrix.copy()
    back = []
    for k in range(n-1, 0, -1):
        pivot = a[:k, k].sum()
        if not pivot:
            raise ArithmeticError('cycle transitions below floating-point range')
        incoming = a[k, :k].copy()
        a[:k, :k] += np.outer(a[:k, k]/pivot, incoming)
        back.append((pivot, incoming))
    # Logarithms here prevent overflow of *ratios* of tiny exit rates.
    logp = np.zeros(n)
    for k, (pivot, incoming) in enumerate(reversed(back), 1):
        logp[k] = logsumexp(logp[:k], b=incoming)-np.log(pivot)
    return np.exp(logp-logsumexp(logp))


def _periodic(matrix, initial):
    groups = _closed_classes(matrix)
    if len(groups) == 1:
        q = np.zeros(len(matrix))
        q[groups[0]] = _stationary(matrix[np.ix_(groups[0], groups[0])])
        return q
    if initial is None:
        raise ValueError('multiple stationary classes require an initial distribution')
    # Assign transient mass to closed classes by positive elimination.
    order = np.concatenate(groups)
    other = np.setdiff1d(np.arange(len(matrix)), order)
    order = np.r_[order, other]
    m = matrix[np.ix_(order, order)].copy()
    p = initial[order].copy()
    for k in range(len(p)-1, len(p)-len(other)-1, -1):
        pivot = m[:k, k].sum()
        if not pivot:
            raise ArithmeticError('transient rates below floating-point range')
        fraction = m[:k, k]/pivot
        m[:k, :k] += np.outer(fraction, m[k, :k])
        p[:k] += fraction*p[k]
        p[k] = 0.
    q = np.zeros(len(p))
    q[order] = p
    for g in groups:
        q[g] = q[g].sum()*_stationary(matrix[np.ix_(g, g)])
    return q/q.sum()


@dataclass(frozen=True)
class TunnelStep:
    """One isolated, dephased Landau-Zener passage between sorted levels."""
    segment: int
    lower: int
    field_t: np.ndarray
    splitting_cm: float
    adiabatic_probability: float
    diabatic_probability: float
    edge_widths: float
    distortion_bound: float
    bath_activity: float


@dataclass(frozen=True)
class Intercepts:
    """Times and longitudinal intercepts from the piecewise linear loop."""
    coercive_time_s: np.ndarray
    coercive_t: np.ndarray
    remanent_time_s: np.ndarray
    remanent_mu_b: np.ndarray


def _intersections(t, x, y):
    # Each segment owns its right endpoint. Include an isolated tangency.
    if np.any((x[1:] == 0.) & (x[:-1] == 0.)):
        raise ValueError('zero plateau has no unique intercept')
    idx, = np.where(((x[:-1] < 0.) & (x[1:] >= 0.)) | ((x[:-1] > 0.) & (x[1:] <= 0.)))
    u = -x[idx]/(x[idx+1]-x[idx])
    return (1-u)*t[idx]+u*t[idx+1], (1-u)*y[idx]+u*y[idx+1]


@dataclass(frozen=True)
class SweepResult:
    """Node observables and increments per interval. Heat is into the spin."""
    times_s: np.ndarray
    fields_t: np.ndarray
    populations: np.ndarray
    moment_mu_b: np.ndarray
    energy_cm: np.ndarray
    entropy_kb: np.ndarray
    work_cm: np.ndarray
    heat_cm: np.ndarray
    entropy_production_kb: np.ndarray

    def intercepts(self, direction):
        """Project onto a common axis and report all isolated zero contacts.

        A segment includes the right endpoint. The start of the trace
        is excluded to avoid double counting on a closed periodic loop.
        Refine the field grid near a crossing before interpreting it.
        """
        n = _real_array(direction, 'direction')
        if n.shape != (3,) or not np.any(n):
            raise ValueError('provide a nonzero Cartesian direction')
        n = n/np.hypot.reduce(n)
        m, b = self.moment_mu_b @ n, self.fields_t @ n
        return Intercepts(*_intersections(self.times_s, m, b),
                          *_intersections(self.times_s, b, m))

    @property
    def first_law_error_cm(self):
        return np.diff(self.energy_cm)-self.work_cm-self.heat_cm

    @property
    def magnetic_work_cm(self):
        """Trapezoidal estimate of -mu_B integral M.dB from sampled moments."""
        mid = .5*(self.moment_mu_b[1:]+self.moment_mu_b[:-1])
        return -aniso.MUB_CM*np.einsum('ia,ia->i', mid, np.diff(self.fields_t, axis=0))


class FieldSweep:
    """A sampled isothermal Pauli master equation for an imposed field.

    Direct input uses fixed transported labels, including at any symmetry
    crossing. Give energies in a *common* zero at all nodes, moments in
    mu_B with axes (node, xyz, state), and column generators in s^-1.
    See from_model to build adiabatic nodes from spin-phonon couplings.
    """

    def __init__(self, temperature, times_s, fields_t, energies_cm, moment_mu_b, generator):
        self.temperature = _scalar(temperature, 'temperature')
        self.times_s, self.fields_t = _timeline(times_s, fields_t)
        e = _real_array(energies_cm, 'energies')
        if e.ndim != 2 or len(e) != len(self.times_s) or e.shape[1] < 2:
            raise ValueError('give at least two energies at each time')
        nodes, n = e.shape
        m = _real_array(moment_mu_b, 'magnetic moments')
        k = _real_array(generator, 'generators')
        if m.shape != (nodes, 3, n) or k.shape != (nodes, n, n):
            raise ValueError('moment or generator shape disagrees with energies')
        off = k.copy()
        rng = np.arange(n)
        off[:, rng, rng] = 0.
        escape = off.sum(axis=1)
        if (not np.isfinite(escape).all() or np.any(off < 0.)
                or not np.allclose(-k[:, rng, rng], escape, rtol=1.e-11, atol=0.)):
            raise ValueError('expected nonnegative rates and zero column sums')
        kt = self.temperature*aniso.KB_CM
        # Check every pair locally, even for states with vanishing
        # canonical population relative to the absolute ground state.
        gap = e[:, :, None]-e[:, None, :]
        up = gap >= 0.
        half = np.exp(-.5*gap[up]/kt)
        rhs = off.swapaxes(1, 2)[up]*half*half
        if not np.allclose(off[up], rhs, rtol=2.e-9, atol=16*np.nextafter(0., 1.)):
            raise ValueError('generator violates local detailed balance')
        off[:, rng, rng] = -escape
        self.generator = off
        self.energies_cm = e.copy()
        self.moment_mu_b = m.copy()
        self.passages = ()
        self.gap_bound_cm = None
        self.adiabatic_bound = None

    @classmethod
    def from_model(cls, model, temperature, times_s, fields_t, *, tunnels=None,
                   max_adiabatic=.05, gap_tolerance_cm=1.e-9, **bath):
        """Evaluate direct and optional Raman rates in sorted eigenstates.

        Field increments are linear. A bound screens unresolved crossings
        and rapid ramps. To replace an isolated crossing interval by a
        dephased passage, give tunnels={segment_index: lower_level_index}.
        Both indices are zero based. Other keywords go to model.rates.
        """
        from . import aniso_tunneling as qt
        from .magrelax import SpinPhononModel

        if not isinstance(model, SpinPhononModel) or model.moment is None:
            raise ValueError('give a SpinPhononModel with moments')
        t = _scalar(temperature, 'temperature')
        ts, b = _timeline(times_s, fields_t)
        floor = _scalar(gap_tolerance_cm, 'gap tolerance', zero=True)
        limit = _scalar(max_adiabatic, 'adiabatic threshold')
        n = len(model.energies_cm)
        if tunnels is None:
            tunnels = {}
        if not isinstance(tunnels, dict) or any(
                not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < size
                for k, v in tunnels.items() for i, size in ((k, len(b)-1), (v, n-1))):
            raise ValueError('give valid segment and lower level indices')
        h0 = np.diag(model.energies_cm)
        a = aniso.MUB_CM*model.moment
        e = np.array([np.linalg.eigvalsh(h0+np.einsum('a,aij->ij', h, a)) for h in b])
        floor = max(floor, 64*np.finfo(float).eps*max(1., abs(e).max()))
        gaps = np.diff(e, axis=1)
        if np.any(gaps <= floor):
            raise ValueError('degenerate sweep node, supply transported labels or resolve the gap')
        dt = np.diff(ts)
        lower = np.empty(len(dt))
        eta = np.empty(len(dt))
        passages = []
        if tunnels:
            electronic = aniso.SpinOrbitModel(model.energies_cm, model.moment*0., model.moment)
        for i, db in enumerate(np.diff(b, axis=0)):
            span = np.ptp(np.linalg.eigvalsh(np.einsum('a,aij->ij', db, a)))
            bound = .5*(gaps[i]+gaps[i+1]-span)
            if i in tunnels:
                length = np.linalg.norm(db)
                if not length:
                    raise ValueError('a tunnel passage requires a nonzero ramp')
                z = qt.crossing(electronic, (0., length), db, offset=b[i],
                                lower=tunnels[i], atol_cm=floor)
                p = z.passage(length/dt[i])
                if p.edge_widths < 8. or p.distortion_bound > .05:
                    raise ValueError(f'inadequate Landau-Zener asymptotes at segment {i}')
                passages.append((i, z, p))
                bound[z.lower] = np.inf
            lower[i] = min(bound)
            if lower[i] <= floor:
                raise ValueError(f'unresolved gap on segment {i}, refine the sweep')
            eta[i] = qt.HBAR_CM_S*span/(2*dt[i]*lower[i]**2)
            if eta[i] > limit:
                raise ValueError(f'adiabatic test failed on segment {i}')
        cache = {}

        def rates(h):
            key = tuple(h)
            if key not in cache:
                r = model.rates(t, field=h, **bath)
                cache[key] = (r.magnetic_moments, r.total.generator)
            return cache[key]

        moments, generators = zip(*(rates(h) for h in b), strict=True)
        out = cls(t, ts, b, e, moments, generators)
        steps = []
        for i, z, p in passages:
            active = np.stack([generators[i], rates(z.vector_t)[1], generators[i+1]])
            activity = -np.diagonal(active, axis1=1, axis2=2).min()*dt[i]
            if activity > .05:
                raise ValueError(f'bath too active for a closed passage on segment {i}')
            # Preserve rare jumps even when the complementary
            # probability has rounded to exactly one.
            speed = np.linalg.norm(b[i+1]-b[i])/dt[i]
            exponent = np.pi*z.splitting_cm**2/(2*qt.HBAR_CM_S*z.slope_difference_cm_t*speed)
            steps.append(TunnelStep(i, z.lower, z.vector_t, z.splitting_cm,
                                    p.switch_probability, float(np.exp(-exponent)),
                                    p.edge_widths, p.distortion_bound, float(activity)))
        out.passages = tuple(steps)
        out.gap_bound_cm = lower
        out.adiabatic_bound = eta
        return out

    def _steps(self):
        identity = np.eye(self.energies_cm.shape[1])
        events = {p.segment: p for p in self.passages}
        for i, dt in enumerate(np.diff(self.times_s)):
            if i in events:
                p = events[i]
                j, a = p.lower, p.adiabatic_probability
                jump = identity.copy()
                d = p.diabatic_probability
                jump[j:j+2, j:j+2] = [[a, d], [d, a]]
                yield identity, jump, identity
            else:
                yield (_thermal_map(self.generator[i], .5*dt), identity,
                       _thermal_map(self.generator[i+1], .5*dt))

    def propagator(self):
        """Column-stochastic map from the first node to the last."""
        a = np.eye(self.energies_cm.shape[1])
        for start, jump, end in self._steps():
            a = end @ (jump @ (start @ a))
        return a/a.sum(axis=0)

    def run(self, initial=None, *, periodic=False):
        """Relax an initial population, defaulting to equilibrium.

        For a repeated cycle request periodic=True. A disconnected cycle
        needs initial weights for its closed classes. The result gives
        the invariant distribution even if the map itself is periodic.
        """
        if not isinstance(periodic, (bool, np.bool_)):
            raise ValueError('periodic must be boolean')
        e = self.energies_cm
        kt = aniso.KB_CM*self.temperature
        q = None if initial is None else _probability(initial, e.shape[1])
        if periodic:
            for x in (self.fields_t, e, self.moment_mu_b, self.generator):
                atol = 0. if x is self.generator else 1.e-12
                if not np.allclose(x[0], x[-1], rtol=1.e-10, atol=atol):
                    raise ValueError('periodic drive requires matching final and initial nodes')
            q = _periodic(self.propagator(), q)
        elif q is None:
            q = np.exp(-(e[0]-e[0].min())/kt)
            q /= q.sum()
        pop = np.empty_like(e)
        pop[0] = q
        work = np.empty(len(e)-1)
        heat = np.empty_like(work)
        events = {p.segment for p in self.passages}
        for i, (start, jump, end) in enumerate(self._steps()):
            left = start @ pop[i]
            right = jump @ left
            pop[i+1] = end @ right
            pop[i+1] /= pop[i+1].sum()
            if i in events:
                # There is no thermal propagator on a closed passage.
                # Attribute normalization roundoff to the passage itself.
                right = pop[i+1]
            # Center energies within each interval to avoid subtracting
            # nearly equal absolute energies when computing increments.
            a, b = e[i]-e[i, 0], e[i+1]-e[i+1, 0]
            work[i] = left @ (e[i+1]-e[i])+(right-left) @ b
            heat[i] = (left-pop[i]) @ a+(pop[i+1]-right) @ b
        energy = np.einsum('ni,ni->n', pop, e)
        moment = np.einsum('ni,nai->na', pop, self.moment_mu_b)
        entropy = -xlogy(pop, pop).sum(axis=1)
        return SweepResult(self.times_s, self.fields_t, pop, moment, energy, entropy,
                           work, heat, np.diff(entropy)-heat/kt)
