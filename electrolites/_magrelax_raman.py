"""Phonon spectra and two-phonon rates with linear and quadratic coupling."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.constants import c

from ._magrelax_kinetics import _scalar
from ._population import array_module, host
from .aniso import KB_CM

# Golden-rule 2*pi/hbar with all energies and delta functions in wavenumbers.
GOLDEN = 4 * np.pi**2 * c * 100
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(4)


def density(x, nu, gamma, shape):
    """Positive-frequency phonon density. Last axis indexes normal modes."""
    w = abs(x)[..., None]
    if shape == "lorentzian":
        return (gamma / (2 * np.pi)) / ((w - nu) ** 2 + (gamma / 2) ** 2)
    if shape == "damped":
        # Im of the retarded oscillator response, with the same on-resonance
        # height as the Lorentzian. This spectral density vanishes at zero.
        return (2 * gamma * w * nu / np.pi) / (((w - nu) * (w + nu)) ** 2 + (gamma * w) ** 2)
    raise ValueError("unknown spectral shape")


def _bose(x, kt):
    """Emission (x > 0) or absorption (x < 0), no exp of positive numbers."""
    xp = array_module(x)
    u = -abs(x[:, None]) / kt
    return xp.where(x[:, None] > 0, 1., xp.exp(u)) / -xp.expm1(u)


@dataclass(frozen=True)
class RamanGrid:
    """Bounds for each phonon and PV regulator width in cm^-1.

    'symmetric' splits the allowed domain at every boundary, uses four
    Gauss nodes per panel, and sums both mode orders. intervals sets
    the maximum panel length (upper_cm - lower_cm) / intervals.
    'orca' reproduces a mode-ordered midpoint diagnostic. Its finite-grid
    result depends on the order of the modes. Use a strictly positive
    lower bound with a Lorentzian bath and vary it to test IR sensitivity.
    backend="gpu" runs the frequency and mode contractions with CuPy.
    vertices="coherent" adds a supplied quadratic vertex to the amplitude
    from two linear vertices. "linear" and "quadratic" select one term.
    "incoherent" adds their separate probabilities for comparison.
    The ORCA diagnostic only supports the two-linear-vertex term.
    """

    lower_cm: float
    upper_cm: float
    intervals: int
    width: float = 1.
    scheme: str = "symmetric"
    backend: str = "cpu"
    vertices: str = "coherent"

    def __post_init__(self):
        lo = _scalar(self.lower_cm, "lower bound", zero=True)
        if _scalar(self.upper_cm, "upper bound") <= lo:
            raise ValueError("empty Raman frequency interval")
        if (not isinstance(self.intervals, Integral) or isinstance(self.intervals, bool)
                or self.intervals <= 0):
            raise ValueError("intervals must be a positive integer")
        _scalar(self.width, "PV width")
        if self.backend not in ("cpu", "gpu"):
            raise ValueError("Raman backend must be cpu or gpu")
        if self.scheme not in ("symmetric", "orca"):
            raise ValueError("unknown Raman integration scheme")
        if not lo and self.scheme == "orca":
            raise ValueError("the ORCA grid requires a positive lower bound")

        if self.vertices not in ("linear", "quadratic", "coherent", "incoherent"):
            raise ValueError("unknown two-phonon vertices")

    def _curvature(self, quadratic):
        if self.vertices == "linear":
            return None
        if quadratic is None and self.vertices in ("quadratic", "incoherent"):
            raise ValueError("supply quadratic_cm for this vertex selection")
        if quadratic is not None and self.scheme == "orca":
            raise ValueError("use symmetric integration for quadratic vertices")
        return quadratic

    def _amplitudes(self, linear, direct):
        if direct is None:
            return (linear,)
        if self.vertices == "quadratic":
            return (direct,)
        if self.vertices == "incoherent":
            return linear, direct
        return (linear + direct,)

    def _module(self):
        if self.backend == "gpu":
            import cupy
            return cupy
        return np

    def _chunks(self, gap, block):
        lo, hi = float(self.lower_cm), float(self.upper_cm)
        step = (hi - lo) / self.intervals
        if self.scheme == "orca":
            for sign in (1, -1):
                for start in range(0, self.intervals, block):
                    stop = min(start + block, self.intervals)
                    x = sign * (lo + (np.arange(start, stop) + .5) * step)
                    y = np.abs(gap - x)
                    keep = x[(y >= lo) & (y <= hi)]
                    if keep.size:
                        yield keep, np.full_like(keep, step)
            return
        # x+y=gap>=0. Interchange (x,a) <-> (y,b) leaves the integrand
        # invariant. Use just x >= y and drop the factor 1/2. The first
        # interval emits two phonons, the second absorbs and emits one.
        for left, right in ((max(gap / 2, gap - hi), min(hi, gap - lo)),
                            (gap + lo, hi)):
            if left >= right:
                continue
            panels = int(np.ceil((right - left) / step))
            dx = (right - left) / panels
            for start in range(0, panels, max(1, block // 4)):
                stop = min(panels, start + max(1, block // 4))
                z = np.arange(start, stop)[:, None] + .5 * (1 + _GAUSS_X)
                yield left + dx * z.ravel(), np.tile(.5 * dx * _GAUSS_W, stop - start)


def _vertices(v, f, i):
    # A diag(p) B^T contains both time orderings coherently. A common
    # multiple of the identity cancels, so remove it before contraction.
    a = v[:, :, i].copy()
    b = v[:, f, :].copy()
    shift = .5 * (a[:, i] + b[:, f])
    a[:, i] -= shift
    b[:, f] -= shift
    return np.hstack((a, b)), np.hstack((b, a))


def _squares(a, b, p, rx, ry, grid, quadratic):
    """Contract mode pairs in blocks. Return weighted |M|^2 tiles."""
    # Bound temporary space even for many thousands of modes.
    ordered = grid.scheme == "orca"
    xp = array_module(p)
    limit = 262144 if xp is np else 2097152
    side = max(1, int(np.sqrt(limit / len(p))))
    m = len(a)
    for j in range(0, m, side):
        ja = slice(j, j + side)
        ap = None if grid.vertices == "quadratic" else p[:, None, :] * a[None, ja, :]
        for k in range(0, j + 1 if ordered else m, side):
            kb = slice(k, k + side)
            linear = None if ap is None else ap @ b[kb].T
            direct = None if quadratic is None else quadratic[None, ja, kb]
            terms = grid._amplitudes(linear, direct)
            contrib = abs(terms[0])**2
            if len(terms) == 2:
                contrib += abs(terms[1])**2
            contrib = contrib * rx[:, ja, None]
            contrib *= ry[:, None, kb]
            if ordered and j == k:
                contrib = xp.tril(contrib)
                d = xp.arange(contrib.shape[1])
                contrib[:, d, d] *= .5
            yield ja, kb, contrib


def _sum_squares(a, b, p, rx, ry, grid, products, quadratic):
    xp = array_module(p)
    if products is not None:
        # Contract mode indices before the square. Cost linear in the
        # number of modes. Recompute near-cancellations as actual squares.
        def gram(vv, rho):
            result = rho @ vv
            return result.view(xp.complex128).reshape(len(p), p.shape[1], -1)

        prod = (gram(products[0], rx) * gram(products[1], ry)).real
        prod *= p[:, :, None]
        prod *= p[:, None, :]
        out = prod.sum(axis=(1, 2))
        redo = out < 1e-5 * abs(prod).sum(axis=(1, 2))
        if not redo.any():
            return out
        p, rx, ry = p[redo], rx[redo], ry[redo]
    else:
        out = xp.empty(len(p))
        redo = slice(None)
    out[redo] = sum(tile.sum(axis=(1, 2)) for _, _, tile in
                    _squares(a, b, p, rx, ry, grid, quadratic))
    return out


def integrate(e, f, i, v, nu, gamma, shape, t, grid, *, pairs=False, quadratic=None):
    """Downward rates for all temperatures. Optionally keep unordered pairs."""
    xp = grid._module()
    kt = KB_CM * xp.asarray(t)
    gap = e[i] - e[f]
    ordered = grid.scheme == "orca"
    m, n = v.shape[:2]
    quadratic = grid._curvature(quadratic)
    if quadratic is not None:
        quadratic = xp.asarray(quadratic[:, :, f, i])
    a, b = _vertices(v, f, i)
    out = xp.zeros((len(t), m, m) if pairs else (len(t),))
    if quadratic is None and not (a.any() and b.any()):
        return host(out)
    a, b, nu, gamma = map(xp.asarray, (a, b, nu, gamma))
    ei, ef = xp.asarray(e[i] - e), xp.asarray(e[f] - e)
    limit = 262144 if xp is np else 2097152
    products = None
    if quadratic is None and not pairs and not ordered and m > 4*n and m*(2*n)**2 <= 8*limit:
        # Reuse the mode outer products on every frequency block. Split
        # real/imaginary columns so that real densities use real GEMM.
        def outer(z):
            pair = z[:, :, None] * z[:, None, :].conj()
            return xp.ascontiguousarray(pair).view(xp.float64).reshape(m, -1)

        products = (outer(a), outer(b))
    size = 4*n*n if products is not None else max(n, min(n*n, 1024))
    block = max(4, min(limit // 128, limit // max(m, size, len(t))))
    for x, dx in grid._chunks(gap, block):
        x, dx = xp.asarray(x), xp.asarray(dx)
        y = gap - x
        rx = density(x, nu, gamma, shape)
        ry = density(y, nu, gamma, shape)
        weight = (_bose(x, kt) * _bose(y, kt) * (GOLDEN * dx[:, None])).T
        z = xp.hstack((ei - x[:, None], ef + x[:, None]))
        p = z / (z*z + grid.width**2)
        if pairs:
            for ja, kb, tile in _squares(a, b, p, rx, ry, grid, quadratic):
                out[:, ja, kb] += (weight @ tile.reshape(len(x), -1)).reshape(
                    len(t), *tile.shape[1:])
        else:
            out += weight @ _sum_squares(a, b, p, rx, ry, grid, products, quadratic)
    out = host(out)
    if pairs and not ordered:
        out = np.tril(out) + np.triu(out, k=1).transpose(0, 2, 1)
    return out
