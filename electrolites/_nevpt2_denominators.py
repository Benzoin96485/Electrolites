"""Audit retained semicanonical denominators of local and canonical RI models."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf.lib import logger


@dataclass(frozen=True)
class DenominatorOptions:
    """Report all nonpositive and 0 < d < threshold coordinates, in hartree.

    max_warnings limits the stored examples per class and the corresponding
    log messages. Zero suppresses the messages. Counts and extrema are
    always computed when this option is supplied.
    allow_negative opts into signed unshifted denominators only in the
    diagonal canonical RI solver. An exact pole still raises.
    """

    threshold: float = 1e-2
    max_warnings: int = 5
    allow_negative: bool = False

    def __post_init__(self):
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, Real)
            or not 0 <= self.threshold < np.inf
        ):
            raise ValueError("denominator threshold must be nonnegative and finite")
        if (
            isinstance(self.max_warnings, bool)
            or not isinstance(self.max_warnings, Integral)
            or self.max_warnings < 0
        ):
            raise ValueError("max_warnings must be a nonnegative integer")
        if not isinstance(self.allow_negative, bool):
            raise ValueError("allow_negative must be boolean")


@dataclass(frozen=True)
class Denominator:
    """A solver coordinate. Indices are zero based and particles are domain-local."""

    value: float
    holes: tuple[int, ...]
    particles: tuple[int, ...]
    group: int
    channel: int
    koopmans: float
    parity: int


@dataclass(frozen=True)
class DenominatorReport:
    """Active eigenvalues and retained external denominators of one class."""

    root: int
    cls: str
    count: int
    negative: int
    zero: int
    small_positive: int
    minimum: Denominator | None
    nearest_zero: Denominator | None
    minimum_koopmans: float | None
    negative_koopmans: int
    examples: tuple[Denominator, ...]

    @property
    def minimum_gap(self):
        return None if self.minimum is None else self.minimum.value

    @property
    def minimum_absolute_gap(self):
        return None if self.nearest_zero is None else abs(self.nearest_zero.value)


class DyallDenominatorError(ValueError):
    """Unshifted solve rejected a specific local or canonical coordinate."""

    def __init__(self, cls, holes, channel, particles, value, root=None):
        self.root = root
        self.cls = cls
        self.holes = tuple(holes)
        self.channel = int(channel)
        self.particles = tuple(map(int, particles))
        self.value = float(value)
        super().__init__(
            f"nonpositive Dyall denominator in class {cls} {self.holes}, "
            f"channel {self.channel}, particles {self.particles}: {self.value:.15g} Eh"
            + (f" in root {root}" if root is not None else "")
        )


def check_diagonal(cls, key, diag, *, allow_negative=False, imag_shift=0.0, root=None):
    if not diag.size:
        return
    low = diag.min()
    if not np.isfinite(low) or not np.isfinite(diag.max()):
        raise ArithmeticError(f"nonfinite Dyall denominator in class {cls} {key}")
    if low > 0 or imag_shift:
        return
    if allow_negative:
        zeros = diag == 0
        if not zeros.any():
            return
        index = zeros.argmax()
    else:
        index = diag.argmin()
    channel, *particles = np.unravel_index(index, diag.shape)
    raise DyallDenominatorError(cls, key, channel, particles, diag.flat[index], root)


def validate_shift(imag_shift):
    if (
        isinstance(imag_shift, bool)
        or not isinstance(imag_shift, Real)
        or not 0 <= imag_shift < np.inf
    ):
        raise ValueError("imag_shift must be nonnegative and finite")


def validate_denominators(options, *, canonical):
    if options is None:
        return
    if not isinstance(options, DenominatorOptions):
        raise TypeError("denominators must be a DenominatorOptions instance")
    if options.allow_negative and not canonical:
        raise ValueError("allow_negative requires the canonical RI solver")


def _order(d):
    return (abs(d.value), d.value, d.holes, d.particles, d.group, d.channel)


class Scan:
    """Stream one class without storing denominator matrices or all events.

    For two virtuals only a <= b is distinct, and a < b is required
    in the antisymmetric channel. Most blocks need only the first
    admissible entry of each channel. The general path searches sorted
    virtual energies one row at a time.
    """

    def __init__(self, cls, systems, options, root):
        self.root = root
        self.cls = cls
        self.options = options
        self.count = self.negative = self.zero = self.small = 0
        self.minimum = self.nearest = None
        self.examples = []
        # There is no active operator or Koopmans matrix in class H.
        k = (
            []
            if cls == "H"
            else [eq.model.shifts for eq in systems if eq.model.shifts.size]
        )
        self.lowest = min((float(x.min()) for x in k), default=None)
        self.neg_k = sum(int(np.count_nonzero(x < -1e-10)) for x in k)

    def _extrema(self, low, near):
        if self.minimum is None or low.value < self.minimum.value:
            self.minimum = low
        if self.nearest is None or _order(near) < _order(self.nearest):
            self.nearest = near

    def _row(self, values, label):
        negative = int(np.searchsorted(values, 0.0))
        nonpositive = int(np.searchsorted(values, 0.0, side="right"))
        end = max(nonpositive, int(np.searchsorted(values, self.options.threshold)))
        self.negative += negative
        self.zero += nonpositive - negative
        self.small += end - nonpositive
        nearest = min(
            range(max(0, negative - 1), min(len(values), negative + 1)),
            key=lambda k: abs(values[k]),
        )
        self._extrema(label(0), label(nearest))
        cap = int(self.options.max_warnings)
        if cap and end:
            # Candidates on each side closest to zero. Bounded memory
            # even for a threshold exceeding every denominator.
            for k in range(max(0, negative - cap), min(end, negative + cap)):
                self.examples.append(label(k))
            self.examples.sort(key=_order)
            del self.examples[cap:]

    def block(self, eq, group, holes, virtual):
        m = eq.model
        p = m.particles
        nv = len(virtual) if p else 0
        if p and not nv:
            return
        if nv > 1 and np.any(virtual[:-1] > virtual[1:]):
            raise ValueError("particle energies are not in semicanonical order")
        same = len(holes) == 2 and holes[0] == holes[1]
        shift = sum(eq.fc[i, i] for i in holes)
        for channel, (omega, parity) in enumerate(zip(m.shifts, m.parity)):
            if not eq.ordered and same and parity < 0:
                continue
            first = int(p == 2 and parity < 0)
            if p == 2 and nv <= first:
                continue
            base = omega - shift
            if p == 0:
                start, leading, n = (), base, 1
            elif p == 1:
                start, leading, n = (0,), base + virtual[0], nv
            else:
                start = (0, first)
                if self.cls == "H":
                    i, j = holes
                    # Use the same subtraction order as the tile contraction.
                    leading = (virtual[0] - eq.fc[i, i]) + (
                        virtual[first] - eq.fc[j, j]
                    )
                else:
                    leading = base + virtual[0] + virtual[first]
                n = nv * (nv + 1 - 2 * first) // 2
            self.count += n

            def entry(parts, value):
                return Denominator(
                    float(value),
                    holes,
                    parts,
                    group,
                    channel,
                    float(omega),
                    int(parity),
                )

            if leading > 0 and leading >= self.options.threshold:
                low = entry(start, leading)
                self._extrema(low, low)
                continue
            if p == 0:
                self._row(np.array([base]), lambda _: entry((), base))
            elif p == 1:
                values = base + virtual
                self._row(values, lambda k: entry((k,), values[k]))
            else:
                for a in range(nv - first):
                    j = a + first
                    if self.cls == "H":
                        left, right = holes
                        values = (virtual[a] - eq.fc[left, left]) + (
                            virtual[j:] - eq.fc[right, right]
                        )
                    else:
                        values = base + virtual[a] + virtual[j:]
                    if values[0] > 0 and values[0] >= self.options.threshold:
                        # This first positive row can be closest to zero.
                        low = entry((a, j), values[0])
                        self._extrema(low, low)
                        break
                    self._row(values, lambda k: entry((a, j + k), values[k]))

    def finish(self, mc):
        if self.options.max_warnings:
            if self.neg_k:
                logger.warn(
                    mc,
                    "Root %d class %s has %d negative active eigenvalues. "
                    "Lowest %.12g Eh. Check the complete denominators.",
                    self.root,
                    self.cls,
                    self.neg_k,
                    self.lowest,
                )
            total = self.negative + self.zero + self.small
            for item in self.examples:
                logger.warn(
                    mc,
                    "Root %d class %s Dyall diagonal %.12g Eh, holes %s, "
                    "particles %s, group %d, channel %d",
                    self.root,
                    self.cls,
                    item.value,
                    item.holes,
                    item.particles,
                    item.group,
                    item.channel,
                )
            if total > len(self.examples):
                logger.warn(
                    mc,
                    "Class %s has %d additional flagged diagonals",
                    self.cls,
                    total - len(self.examples),
                )
        return DenominatorReport(
            self.root,
            self.cls,
            self.count,
            self.negative,
            self.zero,
            self.small,
            self.minimum,
            self.nearest,
            self.lowest,
            self.neg_k,
            tuple(self.examples),
        )


def scans(eqs, options, root):
    if options is None:
        return {}
    return {key: Scan(key, group, options, root) for key, group in eqs.items()}


def local_reports(mc, eqs, options, root):
    out = scans(eqs, options, root)
    for k, profile in out.items():
        for group, eq in enumerate(eqs[k]):
            for key, block in eq.blocks.items():
                profile.block(eq, group, key, block.domain.eps if block.domain else ())
    return {k: v.finish(mc) for k, v in out.items()}
