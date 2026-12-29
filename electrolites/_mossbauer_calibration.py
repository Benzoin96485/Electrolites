"""Condition-specific regression for 57Fe isomer shifts."""
from dataclasses import dataclass, field
import warnings

import numpy as np

from ._mossbauer_data import DENSITIES, SHIFTS, SITES
from ._mossbauer_nuclear import _number
from ._population import host


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value.strip()


def _real(values, name):
    x = host(values)
    if x.dtype.kind not in 'fiu' or not x.size or not np.isfinite(x).all():
        raise ValueError(f'{name} must be finite and real')
    return x.astype(float)


@dataclass(frozen=True)
class Protocol:
    """Computational conditions for a set of isomer shifts.

    The geometry label records the geometry protocol, e.g. TPSS, or
    experimental. Use the same label for the calibration and targets.
    Names are case-insensitive. Different functionals, basis sets,
    Hamiltonians and nuclear models need their own calibrations.
    """
    method: str
    fe_basis: str
    ligand_basis: str
    geometry: str
    hamiltonian: str = 'NR'
    nucleus: str = 'POINT'
    environment: str = 'VACUUM'
    density_fitting: str = 'NONE'

    def __post_init__(self):
        for key in self.__dataclass_fields__:
            object.__setattr__(self, key, _label(getattr(self, key), key).upper())


@dataclass(frozen=True)
class Regression:
    """Diagnostics of a fit in the order of its observations.

    The coefficient order for the covariance matrix is (alpha, beta).
    Residuals are observation minus prediction. LOO coefficients use
    the full fit's center. RMSEs and R² use the specified weights.
    """
    names: tuple
    density: np.ndarray
    shift: np.ndarray
    weights: np.ndarray
    residuals: np.ndarray
    r2: float
    rmse: float
    residual_sd: float
    covariance: np.ndarray
    leverage: np.ndarray
    loo_prediction: np.ndarray
    loo_alpha: np.ndarray
    loo_beta: np.ndarray
    loo_rmse: float


@dataclass(frozen=True)
class Calibration:
    """Linear isomer shift in mm/s given a density in bohr^-3.

    delta = alpha * (density - center) + beta
    Include the experimental reference, temperature convention where
    known, and provenance when supplying published coefficients.
    """
    alpha: float
    beta: float
    center: float
    protocol: Protocol
    reference: str
    source: str
    density_range: tuple | None = None
    regression: Regression | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        for key in ('alpha', 'beta', 'center'):
            _number(getattr(self, key), key)
        for key in ('reference', 'source'):
            _label(getattr(self, key), key)
        if not isinstance(self.protocol, Protocol):
            raise ValueError('a calibration requires a Protocol')
        if self.density_range is not None:
            r = _real(self.density_range, 'density_range')
            if r.shape != (2,) or not 0 <= r[0] < r[1]:
                raise ValueError('density_range must be (minimum, maximum)')
            object.__setattr__(self, 'density_range', tuple(map(float, r)))

    def predict(self, density, *, extrapolate='warn'):
        """Convert a density or densities from the matching computational protocol."""
        x = _real(density, 'density')
        if (x < 0).any():
            raise ValueError('negative nuclear density')
        if extrapolate not in ('warn', 'raise', 'allow'):
            raise ValueError("extrapolate must be 'warn', 'raise' or 'allow'")
        if self.density_range is not None and extrapolate != 'allow':
            lo, hi = self.density_range
            if x.min() < lo or x.max() > hi:
                msg = f'density outside calibration range [{lo:g}, {hi:g}] bohr^-3'
                if extrapolate == 'raise':
                    raise ValueError(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)
        return self.alpha*(x-self.center)+self.beta

    def mean_se(self, density):
        """Standard error of the fitted mean in mm/s, excluding target scatter."""
        if self.regression is None:
            raise ValueError('requires a fit with covariance')
        x = _real(density, 'density')-self.center
        v = self.regression.covariance
        return np.sqrt(np.maximum(v[0, 0]*x*x+2*v[0, 1]*x+v[1, 1], 0.))


def fit(density, shift_mm_s, *, protocol, reference, source, center=None,
        weights=None, names=None):
    """Fit an isomer shift calibration and cross-validate every observation.

    Give positive relative inverse-variance weights for weighted least
    squares. Weights are rescaled to mean one. The default is equal
    weights and a center at the weighted mean density. Leave-one-out
    predictions require at least three rows with an identifiable slope
    after removing any single observation.
    """
    x = _real(density, 'density')
    y = _real(shift_mm_s, 'shift_mm_s')
    if x.ndim != 1 or x.size < 3 or y.shape != x.shape or x.min() < 0:
        raise ValueError('supply at least three observations with nonnegative densities')
    n = x.size
    w = np.ones(n) if weights is None else _real(weights, 'weights')
    if w.shape != x.shape or w.min() <= 0 or not np.isfinite(w.sum()):
        raise ValueError('supply a finite positive weight per observation')
    w = w/w.mean()
    names = tuple(range(n)) if names is None else tuple(names)
    if len(names) != n or len(set(names)) != n:
        raise ValueError('supply one distinct name per observation')
    xm, ym = (np.average(z, weights=w) for z in (x, y))
    center = float(xm) if center is None else _number(center, 'center')
    dx = x-xm
    xx = w @ (dx*dx)
    if xx <= 0 or not np.isfinite(xx):
        raise ValueError('density variation required for regression')
    h = w*(1/n+dx**2/xx)
    if np.max(h) >= 1.-1.e-12:
        raise ValueError('leave-one-out fit has insufficient density variation')
    alpha = (w*dx) @ (y-ym)/xx
    beta = ym+alpha*(center-xm)
    residuals = (y-ym)-alpha*dx
    rss = w @ (residuals**2)
    tss = w @ ((y-ym)**2)
    r2 = 1-rss/tss if tss > 0 else np.nan
    # Sherman-Morrison deletion update in the orthogonal (dx, 1) design.
    loo = residuals/(1-h)
    loo_alpha = alpha-w*dx*loo/xx
    loo_beta = ym-w*loo/n+loo_alpha*(center-xm)
    offset = center-xm
    cov = rss/(n-2)*np.array([[1/xx, offset/xx],
                              [offset/xx, offset**2/xx+1/n]])
    diag = Regression(names, x, y, w, residuals, r2, np.sqrt(rss/n),
                      np.sqrt(rss/(n-2)), cov, h, y-loo, loo_alpha, loo_beta,
                      np.sqrt(w @ (loo**2)/n))
    return Calibration(float(alpha), float(beta), center, protocol, reference,
                       source, (x.min(), x.max()), diag)


def romelt(method='B3LYP5', *, ligand_basis='TZVP', geometry='TPSS'):
    """Refit the CP(PPP) points in Römelt, Ye & Neese (2009) SI, pp. S35–S57.

    Available for BP86, TPSS, TPSSh, B3LYP5 and B2PLYP with TZVP ligands
    at TPSS or BP86 geometries. The TPSS geometry, def2-TZVPP ligand set
    omits TPSSh. B3LYP5 uses VWN5, as in ORCA's B3LYP. B2PLYP requires
    separately prepared densities. See docs/M3_MOSSBAUER.md for the
    source, experimental scale, fitting choices and transfer limits.
    """
    p = Protocol(method, 'CP(PPP)', ligand_basis, geometry)
    key = (p.method, p.ligand_basis, p.geometry)
    if key not in DENSITIES:
        raise ValueError(f'no CP(PPP) reference data for {key}, use B3LYP5 for VWN5')
    pages, offsets = DENSITIES[key]
    values = [(name, 11810+x/100, y/100) for name, x, y in zip(SITES, offsets, SHIFTS)
              if x is not None]
    names, density, shifts = zip(*values)
    return fit(density, shifts, names=names, protocol=p, center=11810.,
               reference='Römelt et al. SI experimental shifts (refs. 1, 2), as tabulated',
               source=f'10.1021/ic801535v, SI {pages}, CP(PPP) refit from rounded data')
