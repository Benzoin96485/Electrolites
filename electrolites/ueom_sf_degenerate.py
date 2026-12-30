"""First derivatives at semisimple DF-EOM-SF-CCSD degeneracies.

Use kernel to check a complete spin sector or from_pairs to differentiate
a bracketed cluster of paired roots. See docs/M3_UEOM_SF_DEGENERATE.md.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from . import _eom_degenerate as dense
from . import eom_degenerate as common
from . import ueom_sf_grad as isolated
from ._ueom_sf_left import _slices


__all__ = ['Result', 'kernel', 'from_pairs']


@dataclass(frozen=True)
class Result(common.Result):
    """Ordered SF response matrices. Rows label bras and columns label kets.

    indices count roots in one delta_ms sector. dimension is the full size
    of that sector. gap is measured only among the nsearched roots.
    Left and right rows use the full packed space of both spin directions.
    """

    delta_ms: int
    nsearched: int


def _options(indices, basis, delta_ms, z_tol):
    if (not isinstance(delta_ms, Integral) or isinstance(delta_ms, bool)
            or delta_ms not in (-1, 1)):
        raise ValueError('delta_ms must be -1 or +1')
    isolated._options(0, z_tol, 1.e-7, False)
    return (*common._options(indices, basis), int(delta_ms))


def _sector(t1, delta):
    mapping = _slices(t1, delta)
    n = int(mapping[-1][1].stop)
    full = n + int(_slices(t1, -delta)[-1][1].stop)
    return tuple(sl for sl, _ in mapping), n, full


def _response(mc, indices, delta, dim, nsearched, sub, rn, ln, z_tol):
    from . import _charged_device as backend

    m = len(indices)
    blocks = common._matrices(backend, mc, None, True, True, 'SF', None,
                              sub, sub.left, [None]*m, z_tol)
    dm, d0 = blocks[1], blocks[3]
    particles = np.asarray(mc.mol.nelec)
    target = np.eye(m)[:, :, None] * (particles + np.array([delta, -delta]))
    if (np.max(abs(np.trace(dm, axis1=-2, axis2=-1)-target)) > 1.e-7
            or np.max(abs(np.trace(d0, axis1=-2, axis2=-1)-particles)) > 1.e-7):
        raise RuntimeError('incorrect particle number in SF subspace response')
    return Result('SF', None, indices, None, sub.omega, float(mc.e_tot), sub.spread,
                  sub.gap, sub.condition, dim, sub.right, sub.left, rn, ln, *blocks,
                  int(delta), nsearched)


def kernel(cc, indices, *, delta_ms=-1, basis=None, z_tol=1.e-9):
    """Differentiate a complete, isolated SF cluster in a definite spin sector.

    indices are consecutive, zero-based and ordered by the real parts of
    the energies in that sector alone. The dense solve uses O(dimension**2)
    host storage. Optional basis S replaces R by R S and L by inv(S) L.
    """
    indices, basis, delta_ms = _options(indices, basis, delta_ms, z_tol)
    mc = isolated._reference(cc)
    kept, dim, full = _sector(mc.t1, delta_ms)
    from . import eom_gpu

    sub, _, _, rn, ln = eom_gpu._on_pool(dense.solve)(
        mc, None, True, True, 'SF', indices, kept, full, basis, None)
    return _response(mc, indices, delta_ms, dim, dim, sub, rn, ln, z_tol)


def _window(t1, p, indices, delta, basis):
    """Select a complete tie within the computed roots, without mixing spins."""
    from .ueom_sf_density import _validate

    _validate(t1, p)
    _, dim, _ = _sector(t1, delta)
    block = np.flatnonzero(p.delta_ms == delta)
    if indices[-1] >= len(block):
        raise ValueError('root indices exceed the supplied spin sector')
    if np.any(np.diff(p.energies[block]) < 0.):
        raise ValueError('supply SF roots in increasing energy order')
    if indices[-1]+1 == len(block) and len(block) < dim:
        raise ValueError('include the next higher SF root to bracket the cluster')
    group = block[list(indices)]
    values = p.energies[group]
    spread = float(np.ptp(values))
    if spread > 1.e-9:
        raise ValueError('the selected SF roots are not degenerate')
    omega = float(values.mean())
    gap = float(np.min(abs(np.delete(p.energies[block], indices)-omega), initial=np.inf))
    if gap <= 1.e-7:
        raise ValueError('select the complete, isolated SF cluster')

    right, left = p.right[group], p.left[group]
    # Orthogonal bases on both sides give a condition estimate independent
    # of the particular scale and mixing of the supplied vectors.
    qr, r = np.linalg.qr(right.T)
    ql, ell = np.linalg.qr(left.T)
    if max(np.linalg.cond(r), np.linalg.cond(ell)) > 1.e7:
        raise ValueError('ill-conditioned SF basis')
    smallest = np.linalg.svd(ql.T @ qr, compute_uv=False)[-1]
    if smallest < 1.e-5:
        raise ValueError('ill-conditioned SF spectral projector')
    if basis is not None:
        right = basis.T @ right
        left = np.linalg.solve(basis, left)
    if np.max(abs(left @ right.T-np.eye(len(indices)))) > 1.e-9:
        raise ValueError('SF subspace lost biorthogonality')
    return dense.Space(omega, spread, gap, float(1/smallest), right, left), dim, len(block)


def from_pairs(cc, pairs, indices, *, delta_ms=-1, basis=None, z_tol=1.e-9):
    """Compute ordered derivatives from paired SF roots without a dense Jacobian.

    indices count only the requested spin direction even for mixed pairs.
    Supply the lowest roots through the first root above the complete tie,
    or the whole sector. Check convergence with the number of roots. This
    procedure cannot detect a missing vector in an incomplete Davidson space.
    """
    indices, basis, delta_ms = _options(indices, basis, delta_ms, z_tol)
    mc = isolated._reference(cc)
    # At least the ordered density matrices and copies of both sets of
    # selected vectors (including orthogonal bases) must fit on the host.
    m = len(indices)
    full = _sector(mc.t1, delta_ms)[2]
    lower_mb = 8.e-6*(2*m*m*mc.mol.nao**2+4*m*full)
    if lower_mb > mc.max_memory:
        raise MemoryError(f'SF subspace response needs at least {lower_mb:.0f} MB')
    sub, dim, n = _window(mc.t1, pairs, indices, delta_ms, basis)
    from . import eom_gpu

    rn, ln = eom_gpu._on_pool(_check)(mc, pairs, sub)
    return _response(mc, indices, delta_ms, dim, n, sub, rn, ln, z_tol)


def _check(mc, pairs, sub):
    """Check supplied and transformed vectors using the same intermediates."""
    from ._ueom_sf_left import _residuals

    eom = mc.EOMEESpinFlip()
    imds = eom.make_imds()
    _residuals(eom, imds, pairs.energies, pairs.right, False, 2.e-9)
    _residuals(eom, imds, pairs.energies, pairs.left, True, 1.e-8)
    w = np.full(len(sub.left), sub.omega)
    return (_residuals(eom, imds, w, sub.right, False, 1.e-8),
            _residuals(eom, imds, w, sub.left, True, 1.e-8))
