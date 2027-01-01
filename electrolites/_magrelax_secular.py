"""Frequency-resolved spin density dynamics including degenerate coherences.

The jump amplitudes use the secular construction of Lunghi, arXiv:2507.20716,
Eqs. (11)-(12), with the same broadened frequency integrals and regulator as
the population calculation. No Lamb shifts or secular mixing of distinct
Bohr frequencies. See docs/M3_MAGRELAX.md.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c

from ._magrelax_kinetics import Correlation, _real_array, _scalar, population
from ._magrelax_raman import GOLDEN, _bose, _vertices, density, integrate
from ._population import host
from .aniso import KB_CM

ANGULAR = 2*np.pi*c*100


def _groups(values, tol):
    """Partition by total spread (no chaining through intermediate values)."""
    idx = np.argsort(values, kind="stable")
    ordered = values[idx]
    start = 0
    while start < len(ordered):
        stop = np.searchsorted(ordered, ordered[start]+tol, side="right")
        yield idx[start:stop]
        start = stop


def _two(e, f, i, gap, v, nu, gamma, shape, t, grid, quadratic):
    """Gram matrix of two-phonon amplitudes between equal-gap transitions."""
    p = len(i)
    quadratic = grid._curvature(quadratic)
    if quadratic is None and not v.any():
        return np.zeros((p, p), complex)
    if p == 1:
        rate = integrate(e, f[0], i[0], v, nu, gamma, shape, np.array([t]), grid,
                         quadratic=quadratic)
        return rate.reshape(1, 1)
    m, n = v.shape[:2]
    a, b = np.stack([_vertices(v, low, high) for low, high in zip(f, i)], axis=1)
    xp = grid._module()
    out = xp.zeros((p, p), complex)
    if quadratic is not None:
        w2 = np.moveaxis(quadratic[:, :, f, i], -1, 0)
        if gap == 0:
            # A common scalar curvature multiplies the identity. Remove
            # it before forming the Gram matrix and anticommutator.
            diag = f == i
            w2[diag] -= w2[diag].mean(axis=0)
        w2 = xp.asarray(w2)
    a, b, nu, gamma = map(xp.asarray, (a, b, nu, gamma))
    ei, ef = xp.asarray(e[i, None] - e), xp.asarray(e[f, None] - e)
    limit = 262144 if xp is np else 2097152
    block = max(4, min(limit // 256, limit // max(2*p*n, m, p*min(m, 16)**2)))
    side = max(1, min(m, int(np.sqrt(limit / (p*block)))))
    for x, dx in grid._chunks(gap, block):
        x, dx = xp.asarray(x), xp.asarray(dx)
        y = gap - x
        rx, ry = density(x, nu, gamma, shape), density(y, nu, gamma, shape)
        w = GOLDEN*dx * (_bose(x, KB_CM*t)*_bose(y, KB_CM*t)).ravel()
        z = xp.concatenate([ei[:, None] - x[:, None], ef[:, None] + x[:, None]], axis=2)
        pv = z / (z*z + grid.width**2)
        for j in range(0, m, side):
            u = slice(j, j+side)
            ap = None if grid.vertices == "quadratic" else pv[:, :, None] * a[:, None, u, :]
            for k in range(0, m, side):
                q = slice(k, k+side)
                linear = None if ap is None else ap @ b[:, None, q, :].swapaxes(-2, -1)
                direct = None if quadratic is None else w2[:, None, u, q]
                weight = xp.sqrt((w[:, None]*rx[:, u])[:, :, None]*ry[:, None, q])
                for amp in grid._amplitudes(linear, direct):
                    weighted = (amp*weight).reshape(p, -1)
                    out += weighted @ weighted.conj().T
    return host(out)


@dataclass(frozen=True)
class Sector:
    """Secular block |row><col| with a common signed Bohr frequency.

    decay_rates and vectors diagonalize minus the dissipator in thermal
    coordinates. Rates below the absolute roundoff resolution are included
    in the zero cluster. frequency_cm is (E_row - E_col) / hc.
    """

    row: np.ndarray
    col: np.ndarray
    frequency_cm: float
    decay_rates: np.ndarray
    vectors: np.ndarray
    resolution: float


@dataclass(frozen=True)
class Secular:
    """Lindblad generator in the field eigenbasis, in s^-1.

    dissipator[a,b,c,d] acts on rho[c,d]. The free precession is
    included separately and exactly, without subtracting it from a
    much smaller decay signal.
    """

    energies_cm: np.ndarray
    equilibrium: np.ndarray
    temperature: float
    field: np.ndarray
    magnetic_moment: np.ndarray | None
    dissipator: np.ndarray
    sectors: tuple[Sector, ...]

    @property
    def diagonal_block(self):
        """Instantaneous rates between diagonal density elements only."""
        return np.einsum("iijj->ij", self.dissipator).real

    @property
    def slow_sector(self):
        """Populations and coherences inside degenerate manifolds."""
        return next(s for s in self.sectors if s.frequency_cm == 0)

    def derivative(self, rho, *, interaction_picture=False):
        """Time derivative of a density matrix (or arbitrary operator)."""
        r = np.asarray(rho)
        n = len(self.energies_cm)
        if r.shape != (n, n) or not np.isfinite(r).all():
            raise ValueError("expected a finite matrix in the field eigenbasis")
        val = np.einsum("abcd,cd->ab", self.dissipator, r)
        if not interaction_picture:
            e = self.energies_cm
            val -= 1j*ANGULAR*(e[:, None] - e)*r
        return val

    def _weights(self, operator, slow_only):
        from .magrelax import _operators

        p = self.equilibrium
        a = _operators(operator, (len(p), len(p)), "observable")
        diag = np.diag_indices(len(p))
        a[diag] -= a[0, 0]
        a[diag] -= a.diagonal() @ p
        for s in ((self.slow_sector,) if slow_only else self.sectors):
            # In one frequency sector p[row]/p[col] is constant.
            # Symmetrizing the quantum correlation gives (p[row]+p[col])/2.
            r, k = s.row, s.col
            x = a[r, k] * np.sqrt(.5*(p[r] + p[k]))
            yield s, abs(x.conj() @ s.vectors)**2

    def correlation(self, operator):
        """Zero-frequency autocovariance, including degenerate coherences."""
        s, w = next(self._weights(operator, True))
        positive = s.decay_rates > 0
        plateau = w[~positive].sum()
        if plateau <= 1e-25*w.sum():
            plateau = 0.
        return Correlation(s.decay_rates[positive], w[positive], float(plateau))

    def magnetic_correlation(self, direction=None):
        """Low-frequency magnetic autocovariance in mu_B^2."""
        from .magrelax import _direction

        if self.magnetic_moment is None:
            raise ValueError("no magnetic moment operator was supplied")
        axis = _direction(self.field if direction is None else direction)
        return self.correlation(np.einsum("a,aij->ij", axis, self.magnetic_moment))

    def symmetrized(self, operator, seconds):
        """Real symmetrized covariance including precession at every frequency."""
        times = _real_array(seconds, "time")
        if np.any(times < 0):
            raise ValueError("time must be nonnegative")
        out = np.zeros_like(times)
        for s, weights in self._weights(operator, False):
            if not weights.any():
                continue
            with np.errstate(over="ignore"):
                decay = np.exp(-times[..., None]*s.decay_rates) @ weights
            # Precession at a time long enough to damp the entire sector
            # carries zero weight. Avoid forming a possibly overflowing angle.
            phase_time = np.where(decay > 0, times, 0.)
            out += decay * np.cos(ANGULAR*s.frequency_cm*phase_time)
        return out


def _diagonalize(e, d, sym, tol, temperature):
    n = len(e)
    omega = e[:, None] - e
    for idx in _groups(omega.ravel(), tol):
        row, col = np.unravel_index(idx, omega.shape)
        if np.array_equal(row, col):
            # For distinct energies the zero-frequency block is exactly
            # classical. Form its positive factor from downward transfers,
            # before thermal symmetrization or any dense diagonalization.
            down = np.triu(np.einsum("iijj->ij", d).real, 1)
            p = population(e, down, temperature)
            complement = np.linalg.qr(p.vectors, mode="complete")[0][:, len(p.rates):]
            u = np.column_stack((complement, p.vectors))
            yield Sector(row, col, 0., np.r_[np.zeros(p.stationary_count), p.rates], u, 0.)
            continue
        a = -sym.reshape(n*n, n*n)[np.ix_(idx, idx)]
        a = .5*(a + a.conj().T)
        rates, u = np.linalg.eigh(a)
        limit = 16 * len(idx) * np.finfo(float).eps * np.max(np.abs(rates))
        if rates[0] < -limit:
            raise ArithmeticError("non-dissipative secular block")
        rates[rates <= limit] = 0.
        yield Sector(row, col, float(omega[row, col].mean()), rates, u, float(limit))


def solve(model, temperature, *, field=(0., 0., 0.), fwhm=10., min_gap=.1,
          shape="lorentzian", raman=None, degenerate_cm=1e-8, memory_mb=512.):
    """Build dissipator, thermal symmetrization and all frequency sectors."""
    from .magrelax import _bath

    t = _scalar(temperature, "temperature")
    tol = _scalar(degenerate_cm, "degenerate_cm", zero=True)
    nu = model.frequency_cm
    field, gamma, min_gap = _bath(field, fwhm, nu, min_gap, shape, raman)
    if raman is not None and raman.scheme != "symmetric":
        raise ValueError("the secular solver requires symmetric integration")
    e, v, moment, quadratic = model._field_basis(field)
    n = len(e)
    if 16*n**4*12 > _scalar(memory_mb, "memory_mb")*1e6:
        raise MemoryError("dense secular tensors exceed memory_mb")
    e = e.copy()
    for cluster in _groups(e, tol):
        e[cluster] = e[cluster].mean()
    e -= e[0]
    kt = KB_CM*t
    prob = np.exp(-e/kt)
    prob /= prob.sum()
    d = np.zeros((n, n, n, n), complex)
    sym = np.zeros_like(d)
    gap_matrix = e[None, :] - e[:, None]
    allowed = np.flatnonzero(gap_matrix.ravel() >= 0)
    # Only group equal Bohr frequencies, apart from arithmetic roundoff.
    eps = 32 * np.finfo(float).eps * max(1., e[-1])
    # In particular never absorb a resolved level splitting into zero,
    # even with an explicit zero degeneracy tolerance.
    gaps = np.diff(e)
    if np.any(gaps > 0):
        eps = min(eps, .25 * np.min(gaps[gaps > 0]))
    for indices in _groups(gap_matrix.ravel()[allowed], eps):
        f, i = np.unravel_index(allowed[indices], (n, n))
        gap = float(gap_matrix[f, i].mean())
        if gap <= min_gap and raman is None:
            continue
        gram = np.zeros((len(i), len(i)), complex)
        if gap > min_gap:
            w = GOLDEN * density(np.array(gap), nu, gamma, shape) / -np.expm1(-gap/kt)
            vertex = v[:, f, i]
            gram += (vertex.T*w) @ vertex.conj()
        if raman is not None:
            gram += _two(e, f, i, gap, v, nu, gamma, shape, t, raman, quadratic)
        # Each positive gap has an adjoint jump with a Boltzmann weight.
        # The symmetric generator uses its geometric mean in both directions.
        h = np.exp(-gap/(2*kt))
        a, b = f[:, None], f[None, :]
        u, z = i[:, None], i[None, :]
        d[a, b, u, z] += gram
        sym[a, b, u, z] += h*gram
        if gap > 0:
            d[u, z, a, b] += h*(h*gram.conj())
            sym[u, z, a, b] += h*gram.conj()
    # K = sum J^dagger J. Its anticommutator stays within each energy
    # eigenspace and has the same form in thermal coordinates.
    k = .5*np.einsum("aadc->cd", d)
    for gen in (d, sym):
        for j in range(n):
            gen[:, j, :, j] -= k
            gen[j, :, j, :] -= k.T
    sectors = tuple(_diagonalize(e, d, sym, eps, t))
    return Secular(e, prob, t, field, moment, d, sectors)
