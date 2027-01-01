"""Isolated magnetic tunneling resonances and coherent field sweeps.

B in tesla, energies in cm^-1, field speeds in T/s. See M3_ANISO_TUNNELING.md.
"""
from dataclasses import dataclass

import numpy as np
from scipy.constants import c
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from . import aniso
from .aniso_giant_spin import GiantSpin
from .aniso_zeem import _blocks, _check_real

HBAR_CM_S = 1./(2*np.pi*100*c)
_EPS = np.finfo(float).eps


def _index(index, count):
    if (isinstance(index, bool) or not isinstance(index, (int, np.integer))
            or not 0 <= index < count):
        raise ValueError('index out of range')


def _speed(speed):
    _check_real(speed)
    if speed <= 0:
        raise ValueError('speed must be positive in T/s')


def _line(model, direction, offset):
    if isinstance(direction, str):
        raise ValueError('use a single direction')
    n = aniso._orientations(direction, 3)[0][0]
    origin = aniso._field(aniso._real_grid(offset))
    if isinstance(model, GiantSpin):
        h, a = model.h0_cm, model.zeeman
    elif isinstance(model, aniso.SpinOrbitModel):
        h, a = np.diag(model.energies_cm), model.moment
    else:
        raise TypeError('use a GiantSpin or SpinOrbitModel')
    base = h+aniso.MUB_CM*np.einsum('a,aij->ij', origin, a)
    k = aniso.MUB_CM*np.einsum('a,aij->ij', n, a)
    return origin, n, base, k


def _ends(bounds):
    b = aniso._real_grid(bounds)
    if b.shape != (2,) or b[0] == b[1]:
        raise ValueError('give two distinct sweep endpoints')
    return b


def _interval(bounds, h, k, atol_cm):
    _check_real(atol_cm)
    if atol_cm < 0.:
        raise ValueError('atol_cm must be nonnegative')
    lo, hi = sorted(_ends(bounds))
    mid, width = (hi+lo)/2, (hi-lo)/2
    # Include cancellation with a large offset field in the resolution estimate.
    scale = np.linalg.norm(h, np.inf)+max(abs(lo), abs(hi))*np.linalg.norm(k, np.inf)
    return mid, width, max(atol_cm, 64*_EPS*scale)


def _root(fun, mid, width):
    z = brentq(lambda t: fun(mid+width*t), -1., 1., xtol=4*_EPS, rtol=4*_EPS)
    return mid+width*z


def landau_zener(gap_cm, slope_difference_cm_t, speed_t_s):
    """Asymptotic probability to switch diabatic states in one linear sweep.

    Supply the full minimum gap, the positive diabatic slope difference
    and the absolute sweep speed. Real inputs broadcast.
    """
    gap, slope, speed = np.broadcast_arrays(
        *(aniso._real_grid(x) for x in (gap_cm, slope_difference_cm_t, speed_t_s)))
    if np.any(gap < 0) or np.any(slope <= 0) or np.any(speed <= 0):
        raise ValueError('use a nonnegative gap and positive slope difference and speed')
    with np.errstate(divide='ignore', over='ignore', under='ignore'):
        log_exponent = (np.log(np.pi/(2*HBAR_CM_S))+2*np.log(gap)
                        -np.log(slope)-np.log(speed))
        return -np.expm1(-np.exp(log_exponent))


@dataclass(frozen=True)
class Passage:
    """Asymptote with diagnostics for the local two-state approximation."""
    switch_probability: float
    width_t: float
    edge_widths: float
    distortion_bound: float


@dataclass(frozen=True)
class Crossing:
    """Local pair at an interior minimum of an adjacent level separation."""
    field_t: float
    vector_t: np.ndarray
    lower: int
    splitting_cm: float
    resolution_cm: float
    slopes_cm_t: np.ndarray
    outer_gap_bound_cm: float
    mixing_cm_t: float
    margin_t: float

    @property
    def resolved(self):
        return self.splitting_cm > self.resolution_cm

    @property
    def slope_difference_cm_t(self):
        return float(np.ptp(self.slopes_cm_t))

    @property
    def moments_mu_b(self):
        """Diabatic magnetic moments along the sweep, in slope order."""
        return -self.slopes_cm_t/aniso.MUB_CM

    def passage(self, speed_t_s):
        """Asymptotic Landau-Zener result for an isolated resolved passage.

        Check edge_widths >> 1 and distortion_bound << 1, and use a direct
        evolution to test the approximation. A local bracket alone does
        not fix the physical start and end fields of an experiment.
        """
        _speed(speed_t_s)
        if not self.resolved:
            raise ValueError('splitting below resolution')
        v = self.slope_difference_cm_t
        width = max(self.splitting_cm/v, np.sqrt(HBAR_CM_S*speed_t_s/v))
        if width >= self.margin_t:
            raise ValueError('sweep width exceeds isolated bracket')
        error = 2*width*self.mixing_cm_t**2/(self.outer_gap_bound_cm*v)
        p = landau_zener(self.splitting_cm, v, speed_t_s)
        return Passage(float(p), float(width), float(self.margin_t/width), float(error))

    def two_state(self):
        """Local linearization as a SpinOrbitModel, swept along z about zero.

        The synthetic z axis stands for the original sweep direction.
        Fields are displacements from field_t. Other components vanish.
        """
        if not self.resolved:
            raise ValueError('splitting below resolution')
        a = np.zeros((3, 2, 2))
        a[2] = np.diag(self.slopes_cm_t)/aniso.MUB_CM
        h = self.splitting_cm/2*np.array([[0., 1.], [1., 0.]])
        return aniso.SpinOrbitModel.from_hamiltonian(h, a*0., a)


def crossing(model, bracket, direction, *, offset=(0., 0., 0.), lower=0, atol_cm=0.):
    """Locate a single minimum on B = offset + field * unit(direction).

    The bracket must isolate an adjacent pair throughout. Near the
    minimum, diagonalize the projected field derivative for the slopes.
    Exact or numerically unresolved crossings remain flagged.
    """
    origin, n, base, k = _line(model, direction, offset)
    _index(lower, len(base)-1)
    mid, width, floor = _interval(bracket, base, k, atol_cm)
    lo, hi = mid-width, mid+width
    e = np.linalg.eigvalsh(base+mid*k)
    i = lower
    external = min(e[i]-e[i-1] if i else np.inf, e[i+2]-e[i+1] if i+2 < len(e) else np.inf)
    span = np.ptp(np.linalg.eigvalsh(k))
    bound = external-width*span
    if bound <= floor:
        raise ValueError('pair is not guaranteed isolated, narrow the bracket')

    def pair(b):
        energies, u = np.linalg.eigh(base+b*k)
        p = u[:, i:i+2]
        kp = p.conj().T @ k @ p
        return energies[i+1]-energies[i], kp, p

    def derivative(b):
        delta, kp, _ = pair(b)
        return delta*(kp[1, 1]-kp[0, 0]).real

    # Half the derivative of the squared gap stays continuous through a tie.
    values = np.array([derivative(b) for b in np.linspace(lo, hi, 9)])
    if values[0] >= 0 or values[-1] <= 0 or np.any(np.diff(values) <= 0):
        raise ValueError('bracket one interior minimum with locally convex squared gap')
    center = _root(derivative, mid, width)
    delta, kp, p = pair(center)
    slopes, rotation = np.linalg.eigh(kp)
    v = np.ptp(slopes)
    if v <= 64*_EPS*max(np.linalg.norm(k, np.inf), span):
        raise ValueError('no distinct diabatic slopes')
    # In the slope basis the off-diagonal element is half the splitting.
    local = rotation.conj().T @ np.diag([-.5*delta, .5*delta]) @ rotation
    residual = abs(local[1, 1]-local[0, 0])
    if residual > floor:
        raise ValueError('could not resolve the center in this bracket')
    gap = float(2*abs(local[0, 1]))
    mix = float(np.linalg.norm(k @ p-p @ kp, 2))
    if 4*delta*mix**2 >= bound*v**2:
        raise ValueError('external curvature too large for a linear passage')
    return Crossing(float(center), origin+center*n, int(i), gap, float(floor), slopes,
                    float(bound), mix, float(min(center-lo, hi-center)))


@dataclass(frozen=True)
class Quench:
    """A signed crossing of two symmetry sectors, ordered (+, -)."""
    field_t: float
    vector_t: np.ndarray
    slopes_cm_t: np.ndarray
    residual_cm: float
    field_resolution_t: float


def quench(model, bracket, direction, symmetry, *, offset=(0., 0., 0.), indices=(0, 0),
           atol_cm=0.):
    """Zero of the signed energy difference of two symmetry sectors.

    symmetry is a Hermitian involution commuting with H on this line,
    in the supplied model basis. indices selects one rank per sector.
    A signed change distinguishes a true quench from a shallow minimum.
    """
    origin, n, base, k = _line(model, direction, offset)
    mid, width, floor = _interval(bracket, base, k, atol_cm)
    op = np.asarray(symmetry)
    if (op.shape != base.shape or op.dtype.kind not in 'fciu' or not np.isfinite(op).all()
            or not np.allclose(op, op.conj().T, rtol=0., atol=1.e-12)
            or not np.allclose(op @ op, np.eye(len(op)), rtol=0., atol=1.e-12)):
        raise ValueError('expected a Hermitian involution')
    val, u = np.linalg.eigh(op)
    plus, minus = u[:, val > 0], u[:, val < 0]
    if not isinstance(indices, (tuple, list)) or len(indices) != 2:
        raise ValueError('give one index per sector')
    _index(indices[0], plus.shape[1])
    _index(indices[1], minus.shape[1])
    for h in (base, k):
        if np.linalg.norm(plus.conj().T @ h @ minus, 2) > 256*_EPS*np.linalg.norm(h, 2):
            raise ValueError('symmetry is broken on this field line')
    sectors = [(p.conj().T @ base @ p, p.conj().T @ k @ p) for p in (plus, minus)]

    def levels(b):
        return [np.linalg.eigh(h+b*d) for h, d in sectors]

    def signed(b):
        a, z = levels(b)
        return a[0][indices[0]]-z[0][indices[1]]

    samples = np.array([signed(b) for b in np.linspace(mid-width, mid+width, 9)])
    signs = np.sign(samples[abs(samples) > floor])
    if (min(abs(samples[0]), abs(samples[-1])) <= floor
            or np.count_nonzero(np.diff(signs)) != 1):
        raise ValueError('bracket one resolved sign change of the sector difference')
    center = _root(signed, mid, width)
    slopes = []
    for i, (_, d), (e, a) in zip(indices, sectors, levels(center)):
        if np.any(abs(np.delete(e, i)-e[i]) <= floor):
            raise ValueError('unresolved degeneracy within a sector')
        slopes.append(np.vdot(a[:, i], d @ a[:, i]).real)
    v = np.ptp(slopes)
    if width*v <= floor:
        raise ValueError('indistinct slopes at the sector crossing')
    residual = abs(signed(center))
    return Quench(float(center), origin+center*n, np.array(slopes), float(residual),
                  float((residual+floor)/v))


@dataclass(frozen=True)
class Sweep:
    """Endpoint populations in entire degenerate energy blocks."""
    initial_start: int
    initial_size: int
    final_starts: np.ndarray
    final_sizes: np.ndarray
    populations: np.ndarray
    initial_moment_mu_b: float
    final_moment_mu_b: float
    unitarity_error: float
    evaluations: int


def propagate(model, endpoints, direction, speed_t_s, *, offset=(0., 0., 0.), initial=0,
              atol_cm=0., rtol=1.e-9, max_evaluations=100000):
    """Integrate the time-dependent Schrödinger equation for a finite ramp.

    Start in an equal mixture of the levels tied with index initial.
    Endpoints set the sweep sense. The speed must be positive. The dense
    integrator is intended for small systems or a resolved two-state model.
    """
    _speed(speed_t_s)
    _check_real(rtol)
    if (not 1.e-13 <= rtol < 1. or isinstance(max_evaluations, bool)
            or not isinstance(max_evaluations, (int, np.integer)) or max_evaluations <= 0):
        raise ValueError('invalid integration tolerance or evaluation budget')
    _, _, h, k = _line(model, direction, offset)
    _index(initial, len(h))
    start, stop = _ends(endpoints)
    _, _, floor = _interval(endpoints, h, k, atol_cm)
    e, u = np.linalg.eigh(h+start*k)
    block = next(s for s in _blocks(e, floor) if s.start <= initial < s.stop)
    psi = u[:, block].astype(complex)
    size = psi.shape[1]
    final, w = np.linalg.eigh(h+stop*k)
    groups = list(_blocks(final, floor))
    starts = np.array([s.start for s in groups])
    sizes = np.array([s.stop-s.start for s in groups])

    def moment(x):
        return -np.vdot(x, k @ x).real/(size*aniso.MUB_CM)

    # The independent variable is the fraction of the sweep. A common
    # scalar adds only a global phase and can slow explicit integration.
    h0 = h+start*k
    delta = (stop-start)*k
    for matrix in (h0, delta):
        matrix -= np.eye(len(h))*np.trace(matrix)/len(h)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        scale = -1j*abs(stop-start)/(HBAR_CM_S*speed_t_s)
    if not np.isfinite(scale):
        raise ValueError('sweep duration exceeds floating-point range')
    count = 0

    def rhs(t, y):
        nonlocal count
        count += 1
        if count > max_evaluations:
            raise RuntimeError('sweep exceeds max_evaluations, check field range and time scales')
        return scale*((h0+t*delta) @ y.reshape(psi.shape)).ravel()

    result = solve_ivp(rhs, (0., 1.), psi.ravel(), method='DOP853', t_eval=[1.],
                       rtol=rtol, atol=rtol*1.e-3)
    if not result.success:
        raise RuntimeError(result.message)
    out = result.y[:, -1].reshape(psi.shape)
    prob = np.sum(abs(w.conj().T @ out)**2, axis=1)/size
    error = np.linalg.norm(out.conj().T @ out-np.eye(size), 2)
    return Sweep(block.start, size, starts, sizes, np.add.reduceat(prob, starts),
                 float(moment(psi)), float(moment(out)), float(error), count)
