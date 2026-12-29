"""Full-space residuals and class energy intervals for B and E in a fitted CAS."""

from dataclasses import dataclass
from math import fsum
from numbers import Integral, Real
import warnings

import numpy as np

from ._nevpt2_denominators import Denominator
from ._nevpt2_domains import ReferenceExchange


@dataclass(frozen=True)
class RIBoundsOptions:
    """Compare retained amplitudes with the complete reference RI equations.

    workspace_mb (decimal MB) limits additional array storage. virtual_batch
    caps the virtual batch size independently of this budget. refinements
    counts preconditioned residual steps to tighten the spectral intervals.
    These steps affect neither local amplitudes nor energies.
    """

    workspace_mb: float = 256
    virtual_batch: int | None = None
    refinements: int = 1

    def __post_init__(self):
        if (
            isinstance(self.workspace_mb, bool)
            or not isinstance(self.workspace_mb, Real)
            or not 0 < self.workspace_mb < np.inf
        ):
            raise ValueError("RI bounds workspace_mb must be finite and positive")
        for name, x, first in (
            ("refinements", self.refinements, 0),
            ("virtual_batch", self.virtual_batch, 1),
        ):
            if x is None and name == "virtual_batch":
                continue
            if isinstance(x, bool) or not isinstance(x, Integral) or x < first:
                raise ValueError(f"RI bounds {name} must be an integer >= {first}")


@dataclass(frozen=True)
class RIBoundsPlan:
    """Additional storage estimate, excluding the existing reference fit."""

    amplitude_bytes: int
    estimated_bytes: int
    workspace_bytes: int
    virtual_batch: int
    batches: int
    ri_batch: int
    refinements: int


@dataclass(frozen=True)
class RIClassBounds:
    """Signed interval for local minus complete reference RI energy, in Eh.

    residual uses exchange-normalized ordered pairs. missing_pair,
    external and internal are orthogonal support components. one_sided
    is a separate subset of the represented pairs. The spectral interval
    is available only for a numerically resolved positive operator or an
    empty space. It is an exact-arithmetic estimate using floating inputs.
    """

    root: int
    cls: str
    local_energy: float
    linear_energy: float
    hylleraas: float
    residual: float
    missing_pair: float
    external: float
    internal: float
    one_sided: float
    largest_pair: tuple[int, int] | None
    largest_pair_norm: float
    minimum: Denominator | None
    gap_tolerance: float
    coarse_interval: tuple[float, float] | None
    error_interval: tuple[float, float] | None

    @property
    def canonical_interval(self):
        """Range of the complete RI-FIC class energy for this CAS model."""
        if self.error_interval is None:
            return None
        low, high = self.error_interval
        return self.local_energy - high, self.local_energy - low


def _plan(options, fit, nc, n, nv, eqs, memory):
    """Budget the fit transforms, amplitude snapshots and residual tiles."""
    budget = int(1e6 * min(memory, options.workspace_mb))
    amp = sum(b.rhs.size for eq in eqs.values() for b in eq.blocks.values())
    qb, qe = (len(eqs[k].model.shifts) for k in "BE")
    if not nc or not (qb or qe * nv):
        return RIBoundsPlan(0, 0, budget, 0, 0, 0, options.refinements)
    nao, aux = fit.mol.nao, fit.get_naoaux()
    # Y[it,Q], local amplitudes, projected residuals, ordered pair support,
    # holes, extrema and per-channel data. Each tile additionally needs
    # Z[ia,Q], the raw source, its active projection and simultaneous
    # Dyall products and work arrays. The B source has two active indices.
    fixed = 2 * amp + nc * n * aux + 16 * nc**2 + 16 * (qb + qe) + 6 * nv
    ao = 4 * nao**2
    b_work = (n**2 + 16 * qb) * nc**2 if qb else 0
    width = count = 0
    if qe and nv:
        per = nc * aux + nao + (n + 16 * qe) * nc**2 + 16 * qe
        available = budget // 8 - fixed
        capacity = min(available // per, (available - ao) // (nc * aux + nao))
        width = max(1, min(nv, options.virtual_batch or nv, capacity))
        count = (nv + width - 1) // width
    e_work = width * per if width else 0
    ri_tile = width * (nc * aux + nao)
    block = max(1, min(64, aux, (budget // 8 - fixed - ri_tile) // ao))
    estimate = 8 * (fixed + max(ao * block + ri_tile, b_work, e_work))
    if estimate > budget:
        raise MemoryError(
            f"RI bounds need at least {estimate} bytes for one tile, "
            f"available {budget} bytes"
        )
    return RIBoundsPlan(
        amp * 8, estimate, budget, width, count, block, int(options.refinements)
    )


def _minimum(eq, holes, eps):
    """Lowest physical denominator in the canonical basis of each parity."""
    if not len(holes) or (eq.cls == "E" and not len(eps)):
        return None
    parts = () if eq.cls == "B" else (0,)
    shift = 0.0 if not parts else eps[0]
    low = None
    for r, (omega, parity) in enumerate(zip(eq.model.shifts, eq.model.parity)):
        j = len(holes) - 1
        i = j - int(parity < 0)
        if i < 0:
            continue
        value = float(omega + shift - holes[i] - holes[j])
        if low is None or value < low.value:
            low = Denominator(value, (i, j), parts, 0, r, float(omega), int(parity))
    return low


def _dot(x, y):
    return np.einsum("qaij,qaij->qa", x, y)


def _apply(fc, diagonal, x):
    return diagonal[:, :, None, None] * x - fc @ x - x @ fc


def _interval(r, fc, holes, diagonal, parity, steps):
    """Bound <r,A^-1 r> per eigenchannel, with optional trial responses."""
    if len(holes) == 1:
        # No odd two-hole coordinates exist for one inactive orbital.
        r, diagonal, parity = (z[parity > 0] for z in (r, diagonal, parity))
    odd = (parity < 0).astype(int)
    low = diagonal - holes[-1] - holes[-1 - odd, None]
    high = diagonal - holes[0] - holes[odd, None]
    power = _dot(r, r)
    lo, hi = power / high, power / low
    coarse = float(lo.sum()), float(hi.sum())
    if steps:
        # Diagonal hole pairs occur only for even channels. The unused
        # diagonal in an odd channel may be negative even when A is SPD.
        f = fc.diagonal()
        d = diagonal[:, :, None, None] - f[:, None] - f
        a = np.arange(len(f))
        d[:, :, a, a] = np.where(odd[:, None, None], 1, d[:, :, a, a])
        gain = np.zeros_like(power)
        for _ in range(steps):
            z = r / d
            az = _apply(fc, diagonal, z)
            rz, zaz = _dot(r, z), _dot(z, az)
            alpha = np.divide(rz, zaz, out=np.zeros_like(rz), where=zaz > 0)
            gain += alpha * rz
            r = r - alpha[:, :, None, None] * az
            power = _dot(r, r)
            lo = np.maximum(lo, gain + power / high)
            hi = np.minimum(hi, gain + power / low)
    return coarse, (float(lo.sum()), float(hi.sum()))


def _source_b(model, y):
    nc, n, aux = y.shape
    factors = y.reshape(-1, aux)
    k = (factors @ factors.T).reshape(nc, n, nc, n)
    source = np.einsum("itju,qtu->qij", k, model.project.reshape(-1, n, n))
    return source[:, None]


def _source_e(model, y, z):
    nc, n, aux = y.shape
    # k[i,a,j,t] = (ia|jt). The two input patterns of E are reverse,
    # then direct, in the same order as the packed active model.
    k = (z.reshape(-1, aux) @ y.reshape(-1, aux).T).reshape(nc, -1, nc, n)
    left, right = np.split(model.project, 2, axis=1)
    return np.einsum("iajt,qt->qaij", k, right) + np.einsum("jait,qt->qaij", k, left)


class _Accumulator:
    """Accumulate all ordered-hole rows for one canonical virtual tile."""

    def __init__(self, eq, amplitudes, full, local_energy, plan):
        self.eq = eq
        self.amplitudes = amplitudes
        self.full = full
        self.local_energy = local_energy
        self.holes = np.linalg.eigvalsh(eq.fc)
        self.minimum = _minimum(eq, self.holes, full.eps)
        scale = max(
            1.0,
            2 * abs(self.holes).max(initial=0),
            abs(eq.model.shifts).max(initial=0),
            abs(full.eps).max(initial=0) if eq.cls == "E" else 0,
        )
        self.tolerance = float(64 * np.finfo(float).eps * scale)
        self.resolved = self.minimum is None or self.minimum.value > self.tolerance
        self.plan = plan
        self.linear = self.work = 0.0
        self.intervals = np.zeros((2, 2))
        self.power = np.zeros_like(eq.fc)
        self.represented = {}
        self.projected = {}
        for (i, j), b in eq.blocks.items():
            key = tuple(sorted((i, j)))
            if key in self.represented:
                if self.represented[key] is not b.domain:
                    raise ValueError("the E directions must share a virtual domain")
                continue
            self.represented[key] = b.domain
            if eq.cls == "E":
                self.projected[key] = np.zeros_like(b.rhs)

    def _overlap(self, domain, sl):
        return domain.u.T @ self.full.u[:, sl]

    def _lift(self, source, sl):
        """Restore the normalized exchange channels, even for one-sided E."""
        trial = np.zeros_like(source)
        p = self.eq.model.parity[:, None]
        for (i, j), t in self.amplitudes.items():
            if sl is None:
                x = t[:, None]
            else:
                domain = self.eq.blocks[i, j].domain
                x = t[:, sl] if domain is self.full else t @ self._overlap(domain, sl)
            if i == j and not self.eq.ordered:
                trial[:, :, i, i] = x
            else:
                x = x / np.sqrt(2.0)
                trial[:, :, i, j] += x
                trial[:, :, j, i] += p * x
        return trial

    def add(self, source, sl=None):
        model = self.eq.model
        sign = model.parity[:, None, None, None]
        source = 0.5 * (source + sign * source.swapaxes(-1, -2))
        trial = self._lift(source, sl)
        diagonal = model.shifts[:, None]
        if sl is not None:
            diagonal = diagonal + self.full.eps[sl]
        r = source + _apply(self.eq.fc, diagonal, trial)
        r = 0.5 * (r + sign * r.swapaxes(-1, -2))
        self.linear += float(np.vdot(trial, source))
        self.work += float(np.vdot(trial, r))
        self.power += np.einsum("qaij,qaij->ij", r, r)
        for (i, j), total in self.projected.items():
            domain = self.represented[i, j]
            if domain is self.full:
                total[:, sl] = r[:, :, i, j]
            else:
                total += r[:, :, i, j] @ self._overlap(domain, sl).T
        if self.resolved:
            self.intervals += _interval(
                r, self.eq.fc, self.holes, diagonal, model.parity, self.plan.refinements
            )

    def _support(self):
        # Count both orientations of each physical pair. For E the support
        # uses the union of retained directions, before the active map.
        pairs = np.triu(self.power) + np.triu(self.power.T, 1)
        represented = np.zeros(pairs.shape, dtype=bool)
        projected = one = 0.0
        for key in self.represented:
            represented[key] = True
            if self.eq.cls == "B":
                projected += pairs[key]
                continue
            v = self.projected[key]
            projected += float(np.vdot(v, v)) * (1 if key[0] == key[1] else 2)
            if self.eq.ordered and (
                key not in self.eq.blocks or key[::-1] not in self.eq.blocks
            ):
                one += pairs[key]
        outside = float(pairs[represented].sum()) - projected
        if outside < -1e-9 * max(1e-24, projected):
            raise ArithmeticError("nonorthogonal E domain in RI residual")
        largest = float(pairs.max(initial=0))
        pair = None
        if largest:
            pair = tuple(map(int, np.unravel_index(pairs.argmax(), pairs.shape)))
        values = (
            pairs.sum(),
            pairs[~represented].sum(),
            max(0.0, outside),
            projected,
            one,
            largest,
        )
        if not np.isfinite(values).all():
            raise ArithmeticError("nonfinite RI residual")
        norm, missing, outside, inside, one, peak = map(float, np.sqrt(values))
        return norm, missing, outside, inside, one, pair, peak

    def finish(self):
        base = fsum((self.local_energy, -self.linear, -self.work))
        if not np.isfinite(base) or not np.isfinite(self.intervals).all():
            raise ArithmeticError("nonfinite RI energy interval")
        coarse = refined = None
        if self.resolved:
            # For a diagonal operator, a refinement can reverse endpoints
            # separated only by summation roundoff.
            coarse, refined = (
                (base + min(row), base + max(row)) for row in self.intervals
            )
        else:
            warnings.warn(
                f"RI-FIC class {self.eq.cls}, root {self.eq.root} minimum "
                f"gap {self.minimum.value:.6g} Eh is not resolved positive. "
                "No RI energy interval is available.",
                UserWarning,
                stacklevel=4,
            )
        return RIClassBounds(
            self.eq.root,
            self.eq.cls,
            self.local_energy,
            self.linear,
            self.linear + self.work,
            *self._support(),
            self.minimum,
            self.tolerance,
            coarse,
            refined,
        )


class RIBoundBuilder:
    """Save B/E amplitudes only, then stream the full-reference sources."""

    def __init__(self, options, fit, memory, c, a, v, full, eqs):
        self.eqs = {k: eqs[k][0] for k in "BE"}
        self.amplitudes = {k: {} for k in self.eqs}
        self.fit, self.c, self.a, self.v = fit, c, a, v
        self.full = full
        self.plan = _plan(
            options, fit, c.shape[1], a.shape[1], v.shape[1], self.eqs, memory
        )

    def collect(self, eq, block, window, x):
        entries = self.amplitudes[eq.cls]
        if window is None:
            entries[block.key] = x.copy()
        else:
            if block.key not in entries:
                entries[block.key] = np.zeros_like(eq.blocks[block.key].rhs)
            entries[block.key][window] = x

    def _factors(self, external):
        nc = self.c.shape[1]
        elements = nc * external.shape[1] * self.fit.get_naoaux()
        # ReferenceExchange budgets four AO squares per auxiliary row.
        elements += 4 * self.plan.ri_batch * self.c.shape[0] ** 2
        return ReferenceExchange(
            self.fit, self.c, nc, 8e-6 * (elements + 1), external=external
        ).b

    def finish(self, energies):
        reports = {}
        y = self._factors(self.a) if self.plan.ri_batch else None
        for k, eq in self.eqs.items():
            if eq.blocks.keys() != self.amplitudes[k].keys():
                raise ArithmeticError(f"incomplete retained {k} amplitudes")
            acc = _Accumulator(
                eq, self.amplitudes[k], self.full, energies[k], self.plan
            )
            if acc.minimum is not None:
                if k == "B":
                    acc.add(_source_b(eq.model, y))
                else:
                    width = self.plan.virtual_batch
                    for start in range(0, self.full.size, width):
                        sl = slice(start, start + width)
                        z = self._factors(self.v @ self.full.u[:, sl])
                        acc.add(_source_e(eq.model, y, z), sl)
                        del z
            reports[k] = acc.finish()
        return reports
