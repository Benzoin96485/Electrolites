"""Nuclear polarization by optical pumping of ground and excited triplets.

One explicit nucleus coupled to the electronic triplets and retained on the
shelf. See docs/M3_ANISO_OPTICAL_POLARIZATION.md for the conditional states.
"""
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from . import aniso
from ._odmr_lindblad import _reset, _triplet, commutator
from ._population import host
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer
from .aniso_odmr import ODMR
from .aniso_zulf import _adjoint, _axis


@dataclass(frozen=True)
class Relaxation:
    """Isotropic reset and pure dephasing of a single spin per microsecond."""
    reset: float = 0.
    dephasing: float = 0.

    def __post_init__(self):
        _scalar(self.reset, 'spin reset', nonnegative=True)
        _scalar(self.dephasing, 'pure dephasing', nonnegative=True)

    @classmethod
    def from_times(cls, t1_us, t2_us):
        """This local reset model requires T2 <= T1."""
        longitudinal = 1./_scalar(t1_us, 'T1', positive=True)
        transverse = 1./_scalar(t2_us, 'T2', positive=True)
        return cls(longitudinal, transverse-longitudinal)


@dataclass(frozen=True)
class NuclearState:
    """Unnormalized nuclear density in the laboratory spin basis.

    Conditional quantities are NaN where the selected event has zero
    weight. The populations run from +I to -I along the optical axis.
    """
    density: np.ndarray
    axis: np.ndarray

    @property
    def probability(self):
        return np.trace(self.density, axis1=-2, axis2=-1).real

    @property
    def normalized(self):
        p = self.probability[..., None, None]
        return np.divide(self.density, p, out=np.full_like(self.density, np.nan), where=p > 1.e-12)

    @property
    def spin(self):
        return (self.density.shape[-1]-1)/2

    @property
    def populations(self):
        v = _eigenvectors(self.spin, self.axis)
        return np.diagonal(_adjoint(v) @ self.normalized @ v, axis1=-2, axis2=-1).real

    @property
    def vector(self):
        """Dimensionless laboratory <I>/I for the selected subensemble."""
        return np.einsum('...ij,kji->...k', self.normalized, aniso._spin(self.spin)).real/self.spin

    @property
    def polarization(self):
        return self.vector @ self.axis


@dataclass(frozen=True)
class Pumped:
    """The same nucleus conditioned on different electronic subensembles."""
    ground_zero: NuclearState
    ground: NuclearState
    ensemble: NuclearState
    emission_per_us: np.ndarray


def _eigenvectors(spin, axis):
    _, v = np.linalg.eigh(np.einsum('i,ijk->jk', axis, aniso._spin(spin)))
    return v[:, ::-1]


def _projection(v, left, right):
    d = left*v.shape[0]*right
    channel = np.zeros((d*d, d*d), complex)
    for ket in v.T:
        p = np.kron(np.eye(left), np.kron(np.outer(ket, ket.conj()), np.eye(right)))
        channel += np.kron(p, p.conj())
    return channel


def _electron_reset(n):
    a = np.eye(3)
    b = np.eye(n)
    p = np.einsum('ab,cd,ik,jl->aibjckdl', a, a, b, b)
    return p.reshape(9*n*n, -1)/3.-np.eye(9*n*n)


def _field(fields_t):
    b = _real(fields_t, 'fields')
    if b.ndim not in (1, 2) or b.shape[-1] != 3:
        raise ValueError('supply a Cartesian field or an array of fields in tesla')
    return np.atleast_2d(b)


def _pump(pump_per_us):
    p = np.atleast_1d(_real(pump_per_us, 'optical pump'))
    if p.ndim != 1 or p.min() < 0.:
        raise ValueError('supply nonnegative pumping rates')
    return p


class Polarizer:
    """One nucleus in the seven-level optical cycle with local spin relaxation.

    Each relaxation tuple specifies the ground and excited triplet separately.
    'resolved' transfers spin projection populations while preserving nuclear
    coherences. 'coherent' transfers the full joint spin state under optical
    excitation and emission. 'populations' resolves both spin projections
    during every optical jump. No magnetic resonance drive is applied.
    """

    def __init__(self, ground, excited, rates, *, optical_axis=(0., 0., 1.),
                 electron=(Relaxation(), Relaxation()), nuclear=(Relaxation(), Relaxation()),
                 transfer='resolved', max_nuclear_states=3):
        if len(ground.nuclei) != 1:
            raise ValueError('supply exactly one nucleus')
        self.axis = _axis(optical_axis)
        m = ODMR(ground, excited, rates, np.zeros(3), optical_axis=self.axis,
                 max_nuclear_states=max_nuclear_states)
        self._model = m
        self._n = n = m._dims[-1]
        self._zero = _eigenvectors(1., self.axis)[:, 1]
        dark, pump = m._dark.copy(), m._pump.copy()
        g, e, shelf = m._blocks
        v = _eigenvectors((n-1)/2., self.axis)
        proj_n = _projection(v, 3, 1)
        proj_e = _projection(_eigenvectors(1., self.axis), 1, n)
        if transfer == 'coherent':
            pump[e, g] = np.eye(9*n*n)
            dark[g, e] = rates.radiative*np.eye(9*n*n)
        elif transfer == 'populations':
            pump[e, g] = proj_n @ pump[e, g]
            dark[g, e] = proj_n @ dark[g, e]
            dark[g, shelf] = proj_n @ dark[g, shelf]
            dark[shelf, e] = _projection(v, 1, 1) @ dark[shelf, e]
        elif transfer != 'resolved':
            raise ValueError('choose resolved, coherent or populations transfer')
        for block, el, nuc in zip((g, e), electron, nuclear, strict=True):
            identity = np.eye(9*n*n)
            dark[block, block] += (el.reset*_electron_reset(n)+nuc.reset*_reset(3, n)
                                   + el.dephasing*(proj_e-identity)
                                   + nuc.dephasing*(proj_n-identity))
        # The generator is affine in the static field and laser rate.
        offsets = []
        hg0, _, hs0 = _triplet(ground, np.zeros(3), n, [n])
        he0, _, _ = _triplet(excited, np.zeros(3), n, [n])
        for b in np.eye(3):
            hg, _, hs = _triplet(ground, b, n, [n])
            he, _, _ = _triplet(excited, b, n, [n])
            term = np.zeros_like(dark)
            term[g, g] = commutator(hg-hg0)
            term[e, e] = commutator(he-he0)
            term[shelf, shelf] = commutator(hs-hs0)
            offsets.append(term)
        self._operators = np.array([dark, *offsets, pump])

    def _matrix(self, field_t, pump_per_us):
        b = _real(field_t, 'field')
        p = _scalar(pump_per_us, 'pump', nonnegative=True)
        if b.shape != (3,):
            raise ValueError('supply one Cartesian field')
        return np.einsum('k,kab->ab', np.r_[1., b, p], self._operators)

    def _read(self, density):
        n = self._n
        ground, excited, shelf = self._model._unpack(density)
        ground = ground.reshape(-1, 3, n, 3, n)
        excited = excited.reshape(-1, 3, n, 3, n)
        zero = np.einsum('i,aibjc,j->abc', self._zero.conj(), ground, self._zero)
        g = np.trace(ground, axis1=1, axis2=3)
        total = g+np.trace(excited, axis1=1, axis2=3)+shelf
        return Pumped(NuclearState(zero, self.axis), NuclearState(g, self.axis),
                      NuclearState(total, self.axis), (density @ self._model._light).real)

    def steady(self, field_t, pump_per_us, *, backend='cpu', batch_size=32):
        """Broadcast a single pump or field across a scan. Check stationary rank."""
        b = _field(field_t)
        p = _pump(pump_per_us)
        count = max(len(b), len(p))
        weights = np.column_stack([np.ones(count), np.broadcast_to(b, (count, 3)),
                                   np.broadcast_to(p, (count,))])
        d = self._operators.shape[-1]
        chunk = min(_integer(batch_size, 'batch size'), max(1, 2**20//d**2))
        result = np.empty((count, d), complex)
        if backend == 'cpu':
            xp = np
            guard = nullcontext()
        elif backend == 'gpu':
            import cupy as xp
            import cupyx
            guard = cupyx.errstate(linalg='raise')
        else:
            raise ValueError('choose cpu or gpu backend')
        with guard:
            ops = xp.asarray(self._operators.reshape(5, -1))
            for i in range(0, count, chunk):
                sl = slice(i, i+chunk)
                a = (xp.asarray(weights[sl]) @ ops).reshape(-1, d, d)
                a[:, 0] = xp.asarray(self._model._trace)
                s = xp.linalg.svd(a, compute_uv=False)
                if bool(xp.any(s[:, -1] <= 16*d*np.finfo(float).eps*s[:, 0])):
                    raise ValueError('stationary state not resolved, check disconnected spin sectors')
                rhs = xp.zeros((*a.shape[:2], 1), complex)
                rhs[:, 0] = 1.
                result[sl] = host(xp.linalg.solve(a, rhs)[..., 0])
        return self._read(result)

    def _initial(self, initial):
        d = 3*self._n
        state = np.zeros(self._operators.shape[-1], complex)
        g = np.eye(d)/d if initial is None else np.asarray(initial)
        if g.shape != (d, d) or g.dtype.kind not in 'ifcu':
            raise ValueError('initial state must be a ground density matrix')
        state[:d*d] = g.ravel()
        self._model._unpack(state)
        return state

    def transient(self, field_t, pump_per_us, time_us, *, initial=None):
        """Finite illumination of a specified ground density, maximally mixed by default."""
        time = np.atleast_1d(_real(time_us, 'time'))
        if time.ndim != 1 or time.min() < 0.:
            raise ValueError('supply nonnegative times')
        generator = self._matrix(field_t, pump_per_us)
        state = self._initial(initial)
        return self._read(np.array([expm(t*generator) @ state for t in time]))
