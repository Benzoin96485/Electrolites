"""Matrix-free valence orbital gradient response in the real orbital metric."""
from dataclasses import dataclass

import numpy as np

from .ndo_davidson import DavidsonInfo, _iterate, _prepare, solve


@dataclass(frozen=True)
class OrbitalGradientInfo:
    """Eigensolver and preconditioned conjugate gradient diagnostics.

    Internal and spin-breaking Ritz diagnostics refer to the unscaled
    static response. cg_matvecs includes the direct final residual check.
    """
    internal: DavidsonInfo
    spin_breaking: DavidsonInfo | None
    cg_iterations: int
    cg_matvecs: int
    rhs_norm: float
    cg_threshold: float


@dataclass(frozen=True)
class CISGradientInfo:
    """CIS eigenproblem and reference orbital response diagnostics."""
    cis: DavidsonInfo
    internal: DavidsonInfo
    spin_breaking: DavidsonInfo | None
    cg_iterations: int
    cg_matvecs: int
    rhs_norm: float
    cg_threshold: float


class OrbitalResponseError(RuntimeError):
    """The valence Z-vector solve failed to meet its true residual bound."""

    def __init__(self, reason, iterations, residual, threshold):
        self.iterations = iterations
        self.residual = residual
        self.threshold = threshold
        super().__init__(f'valence response CG {reason} at iteration {iterations}, '
                         f'residual {residual:.3e} Eh, threshold {threshold:.3e} Eh')


CISResponseError = OrbitalResponseError


def _cg(action, diagonal, b, threshold, max_cg):
    """Solve H z = -b with a positive diagonal preconditioner."""
    xp = action.xp
    norm = xp.linalg.norm
    z = xp.zeros_like(b)
    r = -b
    error = float(norm(r))
    if error <= threshold:
        return z, 0, 0
    if not bool(xp.all(xp.isfinite(diagonal) & (diagonal > 0))):
        raise OrbitalResponseError('has nonpositive or invalid diagonal', 0, error, threshold)
    p = r/diagonal
    rho = r @ p
    matvecs = 0
    for iteration in range(1, max_cg+1):
        hp = action(p[None])[0]
        matvecs += 1
        curvature = p @ hp
        if not bool(xp.isfinite(curvature) & (curvature > 0)):
            raise OrbitalResponseError('lost positive curvature', iteration, error, threshold)
        alpha = rho/curvature
        z += alpha*p
        r -= alpha*hp
        error = float(norm(r))
        if not np.isfinite(error):
            raise OrbitalResponseError('encountered nonfinite residual', iteration, error, threshold)
        if error <= threshold or iteration == max_cg:
            # The recursive residual can drift from the true residual.
            # Restart at the current iterate if the tentative finish fails.
            r = -b-action(z[None])[0]
            matvecs += 1
            error = float(norm(r))
            if error <= threshold:
                return z, iteration, matvecs
            p = r/diagonal
            rho = r @ p
            continue
        u = r/diagonal
        new = r @ u
        p = u+(new/rho)*p
        rho = new
    raise OrbitalResponseError('did not converge', max_cg, error, threshold)


def _scalar_residual(mf, blocks, b, z):
    """Check H z + b independently via the single-density SCF Fock path."""
    xp = mf._xp
    pieces, rotations = [], []
    start = 0
    for o, v, gap in blocks:
        x = z[start:start+gap.size].reshape(gap.shape)
        t = o @ x @ v.T
        pieces.append(t+t.T)
        rotations.append(x)
        start += gap.size
    f = mf._veff(xp.stack(pieces))
    hz = [(gap*x+o.T @ f[s] @ v).ravel()
          for s, ((o, v, gap), x) in enumerate(zip(blocks, rotations))]
    return float(xp.linalg.norm(xp.concatenate(hz)+b))


def response(mf, blocks, b, tol, cis_info, options, max_cg):
    """Check both required low curvatures before solving the adjoint."""
    breaking = spin_info = None
    if not mf.unrestricted:
        e, _, spin_info = solve(mf, blocks, 3, 1, static=True, **options)
        minimum = float(e[0])
        if minimum <= tol+spin_info.residuals[0]:
            raise ValueError('RHF reference unstable or singular to spin breaking')
        breaking = 4*minimum

    mult = None if mf.unrestricted else 1
    op, diag, controls = _prepare(mf, blocks, mult, 1, static=True, **options)
    e, _, internal = _iterate(op, diag, **controls)
    minimum = float(e[0])
    if minimum <= tol+internal.residuals[0]:
        raise ValueError('unstable or singular real orbital response of the SCF reference')
    rhs_norm = float(mf._xp.linalg.norm(b))
    threshold = options['tol']*(1+rhs_norm)
    z, cycles, matvecs = _cg(op, diag, b, threshold, max_cg)
    residual = _scalar_residual(mf, blocks, b, z)
    if not np.isfinite(residual) or residual > threshold:
        raise OrbitalResponseError('failed the independent SCF check', cycles, residual, threshold)
    values = internal, spin_info, cycles, matvecs+1, rhs_norm, threshold
    info = (OrbitalGradientInfo(*values) if cis_info is None
            else CISGradientInfo(cis_info, *values))
    return z, residual, 2*mf._fac*minimum, breaking, info
