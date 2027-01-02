"""Magnetic relaxation from spin-phonon matrix elements (roadmap I10).

Energies, zero-point couplings, widths and frequencies are in cm^-1, fields
in T, temperatures in K and rates in s^-1. Use SpinPhononModel.rates for
populations or SpinPhononModel.secular to retain equal-frequency coherences.
Use ac_susceptibility on either solution for a weak field modulation.
Use FieldSweep for isothermal field ramps and periodic hysteresis.
Use PhononBottleneck for recovery with finite resonant phonon reservoirs.
Use magnetic_pathways on population dynamics for reversal currents and times.
The population gap need not measure magnetic T1. See docs/M3_MAGRELAX.md
and docs/M3_AC_MAGNETISM.md for bath, projection and drive assumptions.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import aniso
from ._magrelax_ac import ACResponse, ACSignal, ac_susceptibility
from ._magrelax_bottleneck import (BottleneckModes, PhononBottleneck, Recovery,
                                    acoustic_mode_count)
from ._magrelax_hysteresis import FieldSweep, Intercepts, SweepResult, TunnelStep
from ._magrelax_kinetics import (Correlation, Population, _energies, _real_array,
                                _scalar, population)
from ._magrelax_pathways import (Pathways, Route, activation_cm, magnetic_pathways,
                                 pathways)
from ._magrelax_qdpt import (ProjectedDerivatives, Projection, displacements,
                             project_qdpt, qdpt_derivatives, wavefunction_overlap)
from ._magrelax_raman import GOLDEN, RamanGrid, density, integrate
from ._magrelax_secular import Secular, Sector, solve as _secular

__all__ = ["SpinPhononModel", "RamanGrid", "Relaxation", "Channels",
           "Pathways", "Route", "pathways", "magnetic_pathways", "activation_cm",
           "BottleneckModes", "PhononBottleneck", "Recovery", "acoustic_mode_count",
           "FieldSweep", "Intercepts", "SweepResult", "TunnelStep",
           "Population", "Correlation", "population", "rates", "ProjectedDerivatives",
           "Projection", "displacements", "project_qdpt", "qdpt_derivatives",
           "wavefunction_overlap", "Secular", "Sector",
           "ACResponse", "ACSignal", "ac_susceptibility"]


def _operators(x, shape, name):
    a = np.asarray(x)
    if (a.shape != shape or a.dtype.kind not in "cfiu" or not np.isfinite(a).all()):
        raise ValueError(f"{name} must be finite with shape {shape}")
    a = a.astype(complex, copy=False)
    adjoint = a.swapaxes(-1, -2).conj()
    if not np.allclose(a, adjoint, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be Hermitian")
    return (a + adjoint) * .5


def _curvature(values, shape, name):
    op = _operators(values, shape, name)
    if not np.allclose(op, op.swapaxes(0, 1), rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be symmetric in its two mode indices")
    return (op + op.swapaxes(0, 1)) * .5


def _frequencies(nu):
    nu = _real_array(nu, "frequency_cm")
    if nu.ndim != 1 or not len(nu) or np.any(nu <= 0):
        raise ValueError("expected a vector of positive vibrational frequencies")
    return nu


def _direction(axis):
    axis = _real_array(axis, "direction")
    if axis.shape != (3,) or not np.any(axis):
        raise ValueError("give a nonzero direction vector")
    return axis / np.hypot.reduce(axis)


def _widths(fwhm, nu):
    g = _real_array(fwhm, "fwhm")
    if g.ndim == 0:
        g = np.full_like(nu, g)
    if g.shape != nu.shape or np.any(g <= 0):
        raise ValueError("expected a positive linewidth or one per mode")
    return g


def _bath(field, fwhm, nu, min_gap, shape, raman):
    min_gap = _scalar(min_gap, "min_gap", zero=True)
    field = aniso._field(field)
    gamma = _widths(fwhm, nu)
    if shape not in ("lorentzian", "damped"):
        raise ValueError("unknown spectral shape")
    if raman is not None:
        if not isinstance(raman, RamanGrid):
            raise ValueError("raman must be a RamanGrid")
        if not raman.lower_cm and shape == "lorentzian":
            raise ValueError("a Lorentzian bath requires a positive infrared cutoff")
    return field, gamma, min_gap


def _channels(e, nu, v, gamma, shape, min_gap):
    f, i = np.where(e[None, :] - e[:, None] > min_gap)
    gap = e[i] - e[f]
    base = GOLDEN * density(gap, nu, gamma, shape) * np.abs(v[:, f, i].T) ** 2
    return f, i, gap, base


@dataclass(frozen=True)
class Channels:
    """Mode-resolved one-phonon transitions, sorted by thermal activity.

    lower/upper index electronic levels. detuning is (gap - mode energy)
    divided by the mode HWHM. activity sums both equilibrium fluxes.
    """

    mode: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    detuning: np.ndarray
    upward: np.ndarray
    downward: np.ndarray
    activity: np.ndarray

    def fraction(self, *, minimum=0., maximum=np.inf):
        """Fraction of all events with minimum <= |detuning| <= maximum."""
        lo = _scalar(minimum, "minimum", zero=True)
        hi = np.inf if maximum == np.inf else _scalar(maximum, "maximum", zero=True)
        if lo > hi:
            raise ValueError("empty detuning interval")
        total = self.activity.sum()
        if not total:
            raise ValueError("no thermal events")
        d = np.abs(self.detuning)
        return float(self.activity[(d >= lo) & (d <= hi)].sum() / total)


@dataclass(frozen=True)
class Relaxation:
    """Population dynamics at one temperature and field.

    total, one_phonon and optional two_phonon are separate solutions.
    The two generators add, their spectral gaps generally do not.
    moment_operator is the physical magnetic moment in the field basis
    in mu_B. Its real diagonal is magnetic_moments.
    """

    total: Population
    one_phonon: Population
    two_phonon: Population | None
    field: np.ndarray
    magnetic_moments: np.ndarray | None
    frequency_cm: np.ndarray
    coupling_cm: np.ndarray
    fwhm: np.ndarray
    shape: str
    min_gap: float
    raman: RamanGrid | None
    moment_operator: np.ndarray | None = None
    quadratic_cm: np.ndarray | None = None

    @property
    def gap_rate(self):
        return self.total.gap_rate

    @property
    def gap_time(self):
        return self.total.gap_time

    def magnetic_correlation(self, direction=None):
        """Longitudinal population contribution to magnetic noise in mu_B^2."""
        if self.magnetic_moments is None:
            raise ValueError("no magnetic moment operator was supplied")
        axis = _direction(self.field if direction is None else direction)
        return self.total.correlation(axis @ self.magnetic_moments)

    def channels(self):
        """Report every nonzero mode-resolved downhill one-phonon channel."""
        p = self.total
        nu = self.frequency_cm
        f, i, gap, base = _channels(p.energies_cm, nu, self.coupling_cm,
                                    self.fwhm, self.shape, self.min_gap)
        row, mode = np.where(base > 0)
        u = -gap[row] / (aniso.KB_CM * p.temperature)
        down = base[row, mode] / -np.expm1(u)
        up = down * np.exp(u)
        activity = 2 * down * p.equilibrium[i[row]]
        order = np.argsort(-activity, kind="stable")
        z = 2 * (gap[row] - nu[mode]) / self.fwhm[mode]
        return Channels(*(a[order] for a in (mode, f[row], i[row], z, up, down, activity)))

    def raman_pairs(self, lower=0, upper=1):
        """Downward two-phonon contributions (s^-1), one per unordered pair.

        The lower triangle including the diagonal sums to the specified
        rate. There is no additional multiplicity factor.
        """
        if self.raman is None:
            raise ValueError("no Raman grid was supplied")
        e = self.total.energies_cm
        if (any(not isinstance(x, Integral) or isinstance(x, bool) for x in (lower, upper))
                or not 0 <= lower < upper < len(e)):
            raise ValueError("need two distinct, ordered level indices")
        return integrate(e, lower, upper, self.coupling_cm, self.frequency_cm, self.fwhm,
                         self.shape, np.array([self.total.temperature]), self.raman,
                         pairs=True, quadratic=self.quadratic_cm)[0]


@dataclass(frozen=True)
class SpinPhononModel:
    """Electronic eigenstates and linear and optional quadratic vertices.

    coupling_cm[a] is dH/dQ_a times the zero-point amplitude, in cm^-1.
    moment is the three-component L + g_e S operator in the same basis,
    the negative of the moment in mu_B. moment_derivative, if supplied,
    is its derivative times the same amplitude, in (mode, xyz, N, N)
    order. A field then changes both the basis and the vertices.

    quadratic_cm[a,b] is the second derivative of H times both
    zero-point amplitudes, in cm^-1. Supply the full symmetric tensor,
    without the Taylor prefactor 1/2. moment_curvature is the analogous
    second derivative of L + g_e S, shape (mode, mode, xyz, N, N).
    The curvature enters two-phonon rates when a RamanGrid is used.
    """

    energies_cm: np.ndarray
    frequency_cm: np.ndarray
    coupling_cm: np.ndarray
    moment: np.ndarray | None = None
    moment_derivative: np.ndarray | None = None
    quadratic_cm: np.ndarray | None = None
    moment_curvature: np.ndarray | None = None

    def __post_init__(self):
        e = _energies(self.energies_cm)
        nu = _frequencies(self.frequency_cm)
        n, m = len(e), len(nu)
        v = _operators(self.coupling_cm, (m, n, n), "coupling_cm")
        object.__setattr__(self, "energies_cm", e)
        object.__setattr__(self, "frequency_cm", nu)
        object.__setattr__(self, "coupling_cm", v)
        if self.moment is not None:
            op = _operators(self.moment, (3, n, n), "moment")
            object.__setattr__(self, "moment", op)
        if self.moment_derivative is not None:
            if self.moment is None:
                raise ValueError("a moment derivative requires a moment operator")
            dm = _operators(self.moment_derivative, (m, 3, n, n), "moment_derivative")
            object.__setattr__(self, "moment_derivative", dm)

        if self.quadratic_cm is not None:
            w = _curvature(self.quadratic_cm, (m, m, n, n), "quadratic_cm")
            object.__setattr__(self, "quadratic_cm", w)
        if self.moment_curvature is not None:
            if self.moment is None:
                raise ValueError("moment curvature requires a moment operator")
            ddm = _curvature(self.moment_curvature, (m, m, 3, n, n), "moment_curvature")
            object.__setattr__(self, "moment_curvature", ddm)
            if self.quadratic_cm is None:
                object.__setattr__(self, "quadratic_cm", np.zeros((m, m, n, n), complex))

    def save_npz(self, path):
        """Save field-independent input for subsequent field and bath sweeps."""
        arrays = {k: getattr(self, k) for k in ("energies_cm", "frequency_cm", "coupling_cm",
                                                 "moment", "moment_derivative",
                                                 "quadratic_cm", "moment_curvature")}
        np.savez_compressed(path, **{k: v for k, v in arrays.items() if v is not None})

    @classmethod
    def load_npz(cls, path):
        """Read the numeric archive written by save_npz."""
        with np.load(path, allow_pickle=False) as data:
            return cls(data["energies_cm"], data["frequency_cm"], data["coupling_cm"],
                       data.get("moment"), data.get("moment_derivative"),
                       data.get("quadratic_cm"), data.get("moment_curvature"))

    @classmethod
    def from_spin_orbit(cls, electronic, frequency_cm, coupling_cm, *, moment_derivative=None,
                        quadratic_cm=None, moment_curvature=None):
        """Use the eigenbasis of a single aniso.SpinOrbitModel manifold."""
        if not isinstance(electronic, aniso.SpinOrbitModel) or len(electronic.parts) != 1:
            raise ValueError("expected a single spin-orbit manifold")
        return cls(electronic.energies_cm, frequency_cm, coupling_cm, electronic.moment,
                   moment_derivative, quadratic_cm, moment_curvature)

    @classmethod
    def from_hamiltonian(cls, h_cm, frequency_cm, coupling_cm, *, moment=None,
                         moment_derivative=None, quadratic_cm=None, moment_curvature=None):
        """Transform matrices from a common orthonormal basis to eigenstates."""
        h = np.asarray(h_cm)
        if h.ndim != 2:
            raise ValueError("expected a Hamiltonian matrix")
        n = len(h)
        e, u = np.linalg.eigh(_operators(h, (n, n), "h_cm"))
        nu = _frequencies(frequency_cm)

        def transform(x, shape, name):
            return u.conj().T @ _operators(x, shape + (n, n), name) @ u

        v = transform(coupling_cm, (len(nu),), "coupling_cm")
        op = None if moment is None else transform(moment, (3,), "moment")
        dm = (None if moment_derivative is None else
              transform(moment_derivative, (len(nu), 3), "moment_derivative"))
        w = (None if quadratic_cm is None else
             transform(quadratic_cm, (len(nu), len(nu)), "quadratic_cm"))
        ddm = (None if moment_curvature is None else
               transform(moment_curvature, (len(nu), len(nu), 3), "moment_curvature"))
        return cls(e, nu, v, op, dm, w, ddm)

    @classmethod
    def from_cartesian(cls, electronic, mol, hessian, derivative, *,
                       moment_derivative=None, curvature=None, moment_curvature=None, mass=None):
        """Project Cartesian derivatives onto zero-point displacements.

        derivative is dH/dR in Hartree/bohr, shape (atom, xyz, N, N),
        in the fixed eigenbasis of electronic. For derivatives of L+g_e S
        in bohr^-1 insert a vector index before the two state indices.
        For the optional second derivatives, prefix another (atom, xyz)
        pair and divide the units by another bohr.
        """
        nu, z = displacements(mol, hessian, mass=mass)
        n = len(electronic.energies_cm)
        shape = (mol.natm, 3, n, n)
        dh = _operators(derivative, shape, "derivative")
        v = np.einsum("max,axij->mij", z, dh) * nist.HARTREE2WAVENUMBER
        dm = None
        if moment_derivative is not None:
            dm = _operators(moment_derivative, (mol.natm, 3, 3, n, n), "moment_derivative")
            dm = np.einsum("max,axkij->mkij", z, dm)
        w = ddm = None
        if curvature is not None:
            d2 = _operators(curvature, (mol.natm, 3) + shape, "curvature")
            w = np.einsum("max,nby,axbyij->mnij", z, z, d2, optimize=True)*nist.HARTREE2WAVENUMBER
        if moment_curvature is not None:
            ddm = _operators(moment_curvature, (mol.natm, 3)*2 + (3, n, n), "moment_curvature")
            ddm = np.einsum("max,nby,axbykij->mnkij", z, z, ddm, optimize=True)
        return cls.from_spin_orbit(electronic, nu, v, moment_derivative=dm,
                                   quadratic_cm=w, moment_curvature=ddm)

    def _field_basis(self, field):
        w = self.quadratic_cm
        if not field.any():
            e, v, op = self.energies_cm, self.coupling_cm, self.moment
        else:
            if self.moment is None:
                raise ValueError("a finite field requires a moment operator")
            b = aniso.MUB_CM * field
            h = np.diag(self.energies_cm) + np.einsum("a,aij->ij", b, self.moment)
            e, u = np.linalg.eigh(h)
            e -= e[0]
            v = self.coupling_cm
            if self.moment_derivative is not None:
                v = v + np.einsum("a,maij->mij", b, self.moment_derivative)
            v = u.conj().T @ v @ u
            op = u.conj().T @ self.moment @ u
            if self.moment_curvature is not None:
                w = w + np.einsum("a,mnaij->mnij", b, self.moment_curvature)
            if w is not None:
                w = u.conj().T @ w @ u
        return e, v, None if op is None else -op, w

    def secular(self, temperature, **kwargs):
        """Full secular density dynamics with the same bath options as sweep.

        degenerate_cm (default 1e-8) merges numerical degeneracies before
        grouping equal Bohr frequencies. memory_mb (512 by default) guards
        allocation of the dense dissipator. Use symmetric Raman grids only.
        """
        return _secular(self, temperature, **kwargs)

    def rates(self, temperature, **kwargs):
        """One temperature, with the field and bath options of sweep."""
        return self.sweep([_scalar(temperature, "temperature")], **kwargs)[0]

    def sweep(self, temperatures, *, field=(0., 0., 0.), fwhm=10., min_gap=.1,
              shape="lorentzian", raman=None):
        """Solve at several temperatures using one field and one phonon grid.

        fwhm is scalar or mode-resolved. min_gap excludes one-phonon
        processes at or below that gap. The two-phonon channel,
        enabled by a RamanGrid, has no such cutoff. Use shape="damped"
        for an oscillator response with a vanishing low-frequency tail.
        """
        t = _real_array(temperatures, "temperatures")
        if t.ndim != 1 or not len(t) or np.any(t <= 0):
            raise ValueError("expected a vector of positive temperatures")
        nu = self.frequency_cm
        field, gamma, min_gap = _bath(field, fwhm, nu, min_gap, shape, raman)
        e, v, moment_operator, w = self._field_basis(field)
        mu = None if moment_operator is None else moment_operator.diagonal(axis1=1, axis2=2).real
        f, i, gap, base = _channels(e, nu, v, gamma, shape, min_gap)
        kt = aniso.KB_CM * t
        down = base.sum(axis=1) / -np.expm1(-gap[None, :] / kt[:, None])
        one = np.zeros((len(t), len(e), len(e)))
        one[:, f, i] = down
        if raman is not None:
            two = np.zeros_like(one)
            for low, high in zip(*np.triu_indices(len(e), 1)):
                two[:, low, high] = integrate(e, low, high, v, nu, gamma, shape, t, raman,
                                               quadratic=w)
        results = []
        for j, temp in enumerate(t):
            total = first = population(e, one[j], temp)
            second = None
            if raman is not None:
                second = population(e, two[j], temp)
                total = population(e, one[j] + two[j], temp)
            results.append(Relaxation(total, first, second, field, mu, nu, v, gamma,
                                      shape, min_gap, raman, moment_operator, w))
        return tuple(results)


def rates(energies_cm, frequency_cm, coupling_cm, temperature, *, quadratic_cm=None, **kwargs):
    """Population dynamics given levels and zero-point vertices, all in cm^-1."""
    model = SpinPhononModel(energies_cm, frequency_cm, coupling_cm, quadratic_cm=quadratic_cm)
    return model.rates(temperature, **kwargs)
