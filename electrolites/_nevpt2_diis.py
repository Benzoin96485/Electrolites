"""Optional residual DIIS for local PC-NEVPT2 linear equations."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class DIISOptions:
    """Pulay settings. The level shift affects the updates only.

    max_diis counts the current vector and its predecessors. One gives
    damped Jacobi updates. history_mb bounds the stored differences and
    their Gram matrix in decimal MB, independently of the H workspace.
    The residual tolerance and maximum iterations remain solver options.
    A positive start requests that many plain updates using lmp2_damp
    and diis_damp1 before beginning DIIS with diis_damp2.
    projected_start retains amplitudes projected from the parent PAOs.
    bias multiplies residual-Gram diagonal entries except the one of
    lowest energy. Use 1 for ordinary DIIS. pair_metric restores the
    spin-free direct-pair residual metric for H and G.
    active_batch bounds the number of distinct active energies solved
    together in A, B, D and E. Degenerate channels stay together.
    """

    max_diis: int = 7
    level_shift: float = 0.2
    diis_damp1: float = 0.5
    diis_damp2: float = 0.0
    lmp2_damp: float = 1.0
    energy_tol: float = 1e-7
    history_mb: float = 128.0
    start: int = 0
    projected_start: bool = True
    bias: float = 1.05
    pair_metric: bool = True
    active_batch: int | None = None

    def __post_init__(self):
        if (
            isinstance(self.max_diis, bool)
            or not isinstance(self.max_diis, Integral)
            or self.max_diis < 1
        ):
            raise ValueError("max_diis must be a positive integer")
        if (
            isinstance(self.start, bool)
            or not isinstance(self.start, Integral)
            or self.start < 0
        ):
            raise ValueError("start must be a nonnegative integer")
        if self.active_batch is not None and (
            isinstance(self.active_batch, bool)
            or not isinstance(self.active_batch, Integral)
            or self.active_batch < 1
        ):
            raise ValueError("active_batch must be None or a positive integer")
        for k in ("projected_start", "pair_metric"):
            if not isinstance(getattr(self, k), bool):
                raise TypeError(f"{k} must be boolean")
        for k in (
            "level_shift",
            "diis_damp1",
            "diis_damp2",
            "lmp2_damp",
            "energy_tol",
            "history_mb",
            "bias",
        ):
            v = getattr(self, k)
            if (
                isinstance(v, bool)
                or not isinstance(v, Real)
                or not np.isfinite(v)
                or v < 0
            ):
                raise ValueError(f"{k} must be finite and nonnegative")
        if self.diis_damp1 >= 1 or self.diis_damp2 >= 1:
            raise ValueError("diis_damp1 and diis_damp2 must be below one")
        if not 0 < self.lmp2_damp <= 1:
            raise ValueError("lmp2_damp must be in (0, 1]")
        if min(self.energy_tol, self.history_mb) <= 0:
            raise ValueError("energy_tol and history_mb must be positive")
        if self.bias < 1:
            raise ValueError("bias must be at least one")


@dataclass(frozen=True)
class DIISStep:
    iteration: int
    energy: float
    delta: float
    residual: float
    rank: int
    restart: bool
    h_max: float | None = None


@dataclass(frozen=True)
class DIISReport:
    label: str
    size: int
    residual_tol: float
    energy_tol: float
    capacity: int
    history_bytes: int
    metric_bytes: int
    matvecs: int
    trace: tuple[DIISStep, ...]
    channels: tuple[int, ...] = ()

    @property
    def converged(self):
        final = self.trace[-1]
        return (
            final.residual <= self.residual_tol and abs(final.delta) <= self.energy_tol
        )

    @property
    def restarts(self):
        return sum(step.restart for step in self.trace)


class DIISConvergenceError(RuntimeError):
    """An unconverged state never enters the result. Inspect report for the trace."""

    def __init__(self, report):
        self.report = report
        last = report.trace[-1]
        super().__init__(
            f"{report.label} DIIS failed to converge after {last.iteration} iterations "
            f"(residual {last.residual:.3e} / {report.residual_tol:.3e}, "
            f"|delta E| {abs(last.delta):.3e} / {report.energy_tol:.3e}, "
            f"rank {last.rank}, restarts {report.restarts})"
        )

    def __reduce__(self):
        return type(self), (self.report,)


class _History:
    """Ring of secants for the affine residual minimization.

    Consecutive differences span all affine combinations including the
    current iterate. Normalize each residual difference and apply that
    same scaling to the corresponding amplitude difference.
    """

    def __init__(self, size, options, label, metric=None, available=None):
        # With a positive penalty, two histories spanning the same
        # residual space can yield different affine coefficients.
        requested = int(options.max_diis) - 1
        if options.bias == 1:
            requested = min(requested, size)
        if available is not None:
            requested = min(requested, available)
        limit = options.history_mb * 1e6

        def cost(m):
            return 8 * (2 * size * m + m * m + 3 * m)

        if requested and cost(1) > limit:
            raise MemoryError(
                f"{label} DIIS needs {cost(1)} bytes for one history difference, "
                f"history_mb={options.history_mb}"
            )
        lo, hi = 0, requested
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cost(mid) <= limit:
                lo = mid
            else:
                hi = mid - 1
        self.capacity = lo
        self.dx = np.empty((lo, size))
        self.dr = np.empty_like(self.dx)
        self.gram = np.empty((lo, lo))
        self.scale, self.energy, self.norm2 = np.empty((3, lo))
        self.metric = metric
        self.penalty = options.bias - 1.0
        self.nbytes = cost(lo)
        self.count = self.next = 0

    def clear(self):
        self.count = self.next = 0

    def _dual(self, v):
        return v if self.metric is None else self.metric * v

    def add(self, dx, dr, r, energy):
        dual = self._dual(dr)
        scale = np.sqrt(dr @ dual)
        if not self.capacity or not scale > 0:
            return
        k = self.next
        self.next = (k + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)
        np.divide(dx, scale, out=self.dx[k])
        np.divide(dr, scale, out=self.dr[k])
        self.scale[k] = scale
        self.energy[k] = energy
        self.norm2[k] = r @ self._dual(r)
        row = self.dr[: self.count] @ (dual / scale)
        self.gram[k, : self.count] = self.gram[: self.count, k] = row

    def mix(self, x, r, energy):
        n = self.count
        if not n:
            return x, r, 0
        dual = self._dual(r)
        projection = self.dr[:n] @ dual
        gram = self.gram[:n, :n]
        if self.penalty:
            # Write the affine weights as e_last + T c in chronological
            # order. Each column of T connects successive iterates.
            # The bias belongs to the *original* residual diagonal, so
            # transform its quadratic and linear parts to the secant basis.
            j = np.arange(n)
            order = (j + self.next) % n
            t = np.zeros((n + 1, n))
            t[j, order] = 1 / self.scale[order]
            t[j + 1, order] = -t[j, order]
            weights = self.penalty * np.append(self.norm2[order], r @ dual)
            weights[np.argmin(np.append(self.energy[order], energy))] = 0.0
            gram = gram + (t.T * weights) @ t
            projection -= weights[-1] * t[-1]
        scale = np.sqrt(np.diag(gram))
        w, q = np.linalg.eigh(gram / scale[:, None] / scale)
        use = w > 64 * np.finfo(float).eps * n * w[-1]
        q = q[:, use]
        coeff = (q @ ((q.T @ (projection / scale)) / w[use])) / scale
        return x - coeff @ self.dx[:n], r - coeff @ self.dr[:n], int(use.sum())


def solve_diis(
    apply,
    rhs,
    diagonal,
    options,
    tol,
    max_cycle,
    label,
    *,
    initial=None,
    left=None,
    groups=1,
    metric=None,
    h_max=None,
    channels=(),
):
    """Minimize the true residual and iterate the unshifted Dyall system.

    Trace energies are linear amplitude contractions, using the explicit
    left source for ordered E. The calling equation evaluates the final
    stationary energy for packed systems.
    """
    energy_tol = options.energy_tol / groups
    trace = []
    history = None
    matvecs = 0

    def value(x):
        return float(x @ (rhs if left is None else left))

    def report():
        return DIISReport(
            label,
            len(rhs),
            tol,
            energy_tol,
            history.capacity if history else 0,
            history.nbytes if history else 0,
            metric.nbytes if metric is not None else 0,
            matvecs,
            tuple(trace),
            channels,
        )

    def action(x):
        nonlocal matvecs
        matvecs += 1
        y = apply(x)
        if not np.isfinite(y).all():
            raise ArithmeticError(f"nonfinite DIIS action for {label}")
        return y

    if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
        raise ValueError(f"invalid Dyall diagonal in {label}")
    x = -rhs / diagonal if initial is None else initial
    r = -rhs - action(x)
    norm = float(np.linalg.norm(r))
    energy = value(x)
    if not np.isfinite([norm, energy]).all():
        raise ArithmeticError(f"nonfinite initial DIIS state for {label}")
    trace.append(DIISStep(0, energy, 0.0, norm, 0, False, h_max(r) if h_max else None))
    if norm <= tol:
        return x, r, report()
    if not max_cycle:
        raise DIISConvergenceError(report())
    inverse = 1.0 / (diagonal + options.level_shift)
    for cycle in range(1, max_cycle + 1):
        if cycle > options.start and history is None:
            history = _History(len(x), options, label, metric, max_cycle - cycle)
        # After meeting only the residual criterion, do one plain update
        # to test the energy change without reintroducing older errors.
        base, error, rank = (
            history.mix(x, r, energy) if history and norm > tol else (x, r, 0)
        )
        scale = (
            1 - options.diis_damp2
            if history
            else options.lmp2_damp * (1 - options.diis_damp1)
        )
        trial = base + scale * inverse * error
        residual = -rhs - action(trial)
        new_norm = float(np.linalg.norm(residual))
        dx, dr = trial - x, residual - r
        # A negative curvature here indicates an invalid Dyall problem.
        # Recheck directly before rejecting tiny, cancellation-prone steps.
        if dx @ dr >= 0 and np.any(dx):
            if dx @ action(dx) <= 0:
                raise ValueError(f"nonpositive Dyall curvature in {label}")
        restart = new_norm > 4 * max(norm, tol)
        if restart:
            # Limit a growing Jacobi or extrapolated step with an exact
            # line search along the preconditioned residual. This step
            # minimizes the quadratic of A x = -rhs, including for E.
            if history:
                history.clear()
            z = inverse * r
            az = action(z)
            curvature = z @ az
            if not curvature > 0:
                raise ValueError(f"nonpositive Dyall curvature in {label}")
            alpha = (r @ z) / curvature
            trial = x + alpha * z
            residual = -rhs - action(trial)
            new_norm = float(np.linalg.norm(residual))
            dx, dr = trial - x, residual - r
        new_energy = value(trial)
        delta = new_energy - energy
        if not np.isfinite([new_norm, new_energy, delta]).all():
            raise ArithmeticError(f"nonfinite DIIS iteration {cycle} for {label}")
        trace.append(
            DIISStep(
                cycle,
                new_energy,
                delta,
                new_norm,
                rank,
                restart,
                h_max(residual) if h_max else None,
            )
        )
        if new_norm <= tol and abs(delta) <= energy_tol:
            return trial, residual, report()
        if history and history.capacity:
            history.add(dx, dr, r, energy)
        x, r, norm, energy = trial, residual, new_norm, new_energy
    raise DIISConvergenceError(report())
