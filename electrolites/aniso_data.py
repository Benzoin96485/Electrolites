"""Magnetic measurements on irregular grids and joint fits to static data.

T in K, field in T, chi*T in cm^3 K/mol, moment in mu_B per complex.
See docs/M3_ANISO_DATA.md for examples, fit statistics and ORCA 7 controls.
"""
from dataclasses import dataclass

import numpy as np

from electrolites import aniso


def _numbers(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in 'fiu' or not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must contain finite real numbers')
    return a.astype(float)


def _grid(temperature, field):
    t, b = np.broadcast_arrays(_numbers(temperature, 'temperature'), _numbers(field, 'field'))
    if np.any(t <= 0):
        raise ValueError('temperatures must be positive in K')
    return t, b


def _moments(energies, op, directions, weights, field, temperatures):
    """One Zeeman diagonalization per direction and field, reused at every T."""
    n = len(energies)
    chunk = max(1, 2**18 // n**2)
    result = np.zeros(len(temperatures))
    for k in range(0, len(weights), chunk):
        a = np.einsum('da,aij->dij', directions[k:k+chunk], op)
        e, v = np.linalg.eigh(np.diag(energies) + (aniso.MUB_CM * field) * a)
        moment = -np.einsum('dij,dij->dj', v.conj(), a @ v).real
        exponent = (e[:, :1] - e) / aniso.KB_CM
        for i, t in enumerate(temperatures):
            p = np.exp(exponent / t)
            result[i] += weights[k:k+chunk] @ ((moment*p).sum(axis=1)/p.sum(axis=1))
    return result


def magnetization(model, temperature, field, *, orientation='powder', order=29, zj=0.):
    """Longitudinal moment in mu_B, with signed fields and broadcast T and B.

    At zJ=0 only the energy levels and diagonal moment elements are needed.
    Otherwise use the full spin mean field separately at each T and bias.
    """
    t, b = _grid(temperature, field)
    directions, weights, label = aniso._orientations(orientation, order)
    if not np.isscalar(zj) or np.iscomplexobj(zj) or not np.isfinite(zj):
        raise ValueError('zJ must be a finite real number in cm^-1')
    # In a powder the remanent projection cancels. For tiny fields
    # integrate dM/dB as in field_susceptibility to retain relative precision.
    scale = sum(abs(sign)*np.linalg.norm(op) for sign, _, op, _ in model.parts)
    tiny = ((b != 0) & (np.abs(b)*scale*aniso.MUB_CM < 1e-5*aniso.KB_CM*t)
            & (label == 'powder'))
    out = np.zeros(t.size)
    if zj:
        for i, (temp, bias) in enumerate(zip(t.flat, b.flat)):
            if tiny.flat[i]:
                continue
            if bias == 0 and label == 'powder':
                model.response(temp, zj=zj)  # Check zero-field stability.
            else:
                out[i] = model._longitudinal(temp, bias, zj, directions, weights)[0]
    else:
        for bias in np.unique(b):
            if bias == 0 and label == 'powder':
                continue  # Antipodal projections cancel exactly.
            idx = np.flatnonzero((b == bias) & ~tiny)
            if not len(idx):
                continue
            temp = t.ravel()[idx]
            for sign, energies, op, _ in model.parts:
                out[idx] += sign * _moments(energies, op, directions, weights, bias, temp)
    if np.any(tiny):
        out[tiny.ravel()] = model.field_susceptibility(
            t[tiny], b[tiny], orientation=label, order=order, zj=zj).moment_mu_b
    return out.reshape(t.shape)


@dataclass(frozen=True)
class Measurements:
    """One table of 'chi_t' (T dM/dB), 'ratio_t' (T M/B) or 'moment'.

    The observed shape is authoritative. Temperature, field and optional
    standard deviations broadcast to it. Specify each isotherm as one row
    by passing temperature[:, None] and field[None, :]. For unequal grids
    use separate tables or paired one-dimensional coordinates.
    """
    observable: str
    temperature: np.ndarray
    observed: np.ndarray
    field: np.ndarray = 0.
    sigma: np.ndarray | None = None
    orientation: str | tuple = 'powder'

    def __post_init__(self):
        if self.observable not in ('chi_t', 'ratio_t', 'moment'):
            raise ValueError("observable must be 'chi_t', 'ratio_t' or 'moment'")
        y = _numbers(self.observed, 'observations')
        t, b = _grid(self.temperature, self.field)
        object.__setattr__(self, 'observed', y)
        object.__setattr__(self, 'temperature', np.broadcast_to(t, y.shape))
        object.__setattr__(self, 'field', np.broadcast_to(b, y.shape))
        object.__setattr__(self, 'orientation', aniso._orientations(self.orientation, 3)[2])
        if self.sigma is not None:
            s = _numbers(self.sigma, 'sigma')
            if np.any(s <= 0):
                raise ValueError('sigma must be positive')
            object.__setattr__(self, 'sigma', np.broadcast_to(s, y.shape))

    def compare(self, model, *, zj=0., order=29):
        """Evaluate the model at these points, in their original order."""
        kwargs = dict(zj=zj, orientation=self.orientation, order=order)
        if self.observable == 'moment':
            calc = magnetization(model, self.temperature, self.field, **kwargs)
        elif (self.observable == 'ratio_t' and self.orientation == 'powder'
              and not zj and np.all(self.field != 0)):
            m = magnetization(model, self.temperature, self.field, **kwargs)
            calc = aniso.MOLAR*self.temperature*(m/self.field)
        else:
            response = model.field_susceptibility(self.temperature, self.field, **kwargs)
            calc = response.chi_t[..., 1 if self.observable == 'chi_t' else 2]
        if not np.all(np.isfinite(calc)):
            raise ValueError(f'undefined {self.observable} at a measurement point')
        return Comparison(self, calc)


@dataclass(frozen=True)
class Comparison:
    data: Measurements
    calculated: np.ndarray

    @property
    def residual(self):
        """Calculated minus observed, in this table's units."""
        return self.calculated - self.data.observed

    def rmse(self, axis=None, *, chi=False):
        """Root mean square error. chi=True divides chi*T residuals by T."""
        r = self.residual
        if chi:
            if self.data.observable == 'moment':
                raise ValueError('chi requires a susceptibility table')
            r = r / self.data.temperature
        return np.sqrt(np.mean(r*r, axis=axis))


@dataclass(frozen=True)
class Fit:
    """Local fit using absolute standard deviations. See fit for caveats."""
    parameters: np.ndarray
    model: aniso.SpinOrbitModel
    zj_cm: float
    comparisons: tuple
    chi_square: float
    dof: int
    rank: int
    active_mask: np.ndarray
    covariance: np.ndarray

    @property
    def stderr(self):
        return np.sqrt(np.diag(self.covariance))


def fit(build, data, guess, *, order=29, bounds=(-np.inf, np.inf)):
    """Joint weighted least squares over Measurements with known sigma.

    build(x) returns a SpinOrbitModel or (model, zJ in cm^-1). Each row of
    guess is a starting vector. Return the lowest cost among successful fits.
    The covariance uses the unscaled inverse information for independent
    absolute errors. It is NaN at active bounds or deficient Jacobian rank.
    """
    from scipy.optimize import least_squares

    tables = (data,) if isinstance(data, Measurements) else tuple(data)
    if not tables or any(d.sigma is None for d in tables):
        raise ValueError('supply measurements with a positive sigma for every point')
    starts = np.atleast_2d(_numbers(guess, 'guess'))
    size = sum(d.observed.size for d in tables)
    if starts.ndim != 2 or starts.shape[1] > size:
        raise ValueError('need one starting vector per row and at least as many data as parameters')

    def evaluate(x):
        value = build(x)
        model, zj = (value, 0.) if isinstance(value, aniso.SpinOrbitModel) else value
        return model, float(zj), tuple(d.compare(model, zj=zj, order=order) for d in tables)

    def residual(x):
        comparisons = evaluate(x)[2]
        return np.concatenate([(c.residual / c.data.sigma).ravel() for c in comparisons])

    fits = [least_squares(residual, x, bounds=bounds, jac='3-point', x_scale='jac',
                          xtol=1e-11, ftol=1e-12, gtol=1e-11) for x in starts]
    if not any(r.success for r in fits):
        raise RuntimeError(f'no fit converged: {fits[0].message}')
    best = min((r for r in fits if r.success), key=lambda r: r.cost)
    _, s, vh = np.linalg.svd(best.jac, full_matrices=False)
    rank = int(np.count_nonzero(s > np.sqrt(np.finfo(float).eps) * s[0]))
    n = len(best.x)
    covariance = np.full((n, n), np.nan)
    if rank == n and not best.active_mask.any():
        inv = vh.T / s
        covariance = inv @ inv.T
    return Fit(best.x, *evaluate(best.x), 2*best.cost, size-n, rank, best.active_mask, covariance)


def fit_lines(centers, pairs, data, guess, *, fit_zj=False, dipolar=False, excited=True,
              order=29, bounds=(-np.inf, np.inf)):
    """Fit isotropic exchange groups of aniso.couple and optionally zJ.

    Each row of guess contains J for groups 0, ..., ng-1, followed by zJ
    if fit_zj is True. All fitted parameters and bounds are in cm^-1.
    """
    centers, pairs = tuple(centers), tuple(pairs)
    dipolar = aniso._dipolar_pairs(dipolar, ((i, j) for i, j, _ in pairs), len(centers))
    groups = {g for _, _, g in pairs}
    ng = len(groups)
    if (not groups or any(type(g) is bool or not isinstance(g, (int, np.integer)) for g in groups)
            or groups != set(range(ng))):
        raise ValueError('number exchange groups from zero without gaps')
    if np.atleast_2d(guess).shape[1] != ng + int(fit_zj):
        raise ValueError('give one guess per group, followed by zJ when fitted')

    def build(x):
        exchange = [(i, j, x[g]) for i, j, g in pairs]
        model = aniso.couple(centers, exchange, dipolar=dipolar, excited=excited)
        return model, x[-1] if fit_zj else 0.

    return fit(build, data, guess, bounds=bounds, order=order)
