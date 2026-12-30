"""Adaptive integration of transmission and absorptance in finite bins."""
import numpy as np


def _partition(edges, lines, limit):
    """Geometric panels in each wing, retaining every original bin edge."""
    points = set(edges)
    lo, hi = edges[0], edges[-1]
    for centre, sigma, gamma, area in lines:
        width = max(sigma, gamma)
        if width == 0.:
            raise ValueError('finite-width profiles required for nonlinear transmission')
        if lo-width <= centre <= hi+width and centre+width == centre:
            raise ValueError('line width below wavenumber resolution')
        reach = max(abs(lo-centre), abs(hi-centre))
        levels = max(0, int(np.ceil(np.log2(reach)-np.log2(width))))
        radii = np.ldexp(width, np.arange(levels))
        # Additional resolution near the tau=1 radii of either pure limit.
        if sigma:
            ratio = np.log(area)-np.log(sigma)-.5*np.log(2.*np.pi)
            if ratio > 0.:
                radii = np.append(radii, sigma*np.sqrt(2.*ratio))
        if gamma:
            r = np.sqrt(area/np.pi)*np.sqrt(gamma)
            if r > gamma:
                radii = np.append(radii, r*np.sqrt(1.-(gamma/r)**2))
        if lo < centre < hi:
            points.add(centre)
        for x in (centre-radii, centre+radii):
            points.update(x[(x > lo) & (x < hi)])
        if len(points)-1 > limit:
            raise RuntimeError('line widths and bin edges require more than max_panels')
    parts = np.array(sorted(points))
    return parts[:-1], parts[1:], np.searchsorted(edges, parts[:-1], side='right')-1


def _quadrature(n, xp):
    x, w = np.polynomial.legendre.leggauss(n)
    return xp.asarray(.5*(x+1.)), xp.asarray(.5*w)


def _average(xp, point, left, right, lines, rule):
    """Integrate both complementary observables, plus the linear control."""
    x, weights = rule
    depth = xp.zeros((len(left), len(x)))
    for centre, sigma, gamma, area in lines:
        # A panel never straddles a centre. Subtract it before interpolation
        # so that frequencies near a narrow line retain relative precision.
        delta = (left-centre)[:, None]*(1.-x)+(right-centre)[:, None]*x
        depth += area*point(delta, sigma, gamma)
    return xp.stack([xp.exp(-depth) @ weights, -xp.expm1(-depth) @ weights,
                     depth @ weights], axis=1)


def _estimate(left, right, lines, methods):
    xp, point, rules = methods
    n = len(left)
    result = np.empty((2, n, 3))
    for i in range(0, n, 4096):
        sl = slice(i, i+4096)
        a, b = xp.asarray(left[sl]), xp.asarray(right[sl])
        for k, rule in enumerate(rules):
            y = _average(xp, point, a, b, lines, rule)
            result[k, sl] = y if xp is np else y.get()
    if not np.all(np.isfinite(result)):
        raise ArithmeticError('non-finite optical depth or transmission')
    return result[1], abs(result[1]-result[0])


def _integrate(edges, lines, optical, methods, rtol, atol, max_refine, max_panels):
    n = len(edges)-1
    if n > max_panels:
        raise RuntimeError('bin edges exceed max_panels')
    if not lines:
        if np.any(optical):
            raise ArithmeticError('optical depth inconsistent with a transparent column')
        return np.tile([1., 0., 0.], (n, 1)), np.zeros((n, 2)), n
    left, right, bins = _partition(edges, lines, max_panels)
    total = np.zeros((n, 3))
    error = np.zeros((n, 2))
    span = np.diff(edges)
    panels = len(left)
    for k in range(max_refine+1):
        estimate, change = _estimate(left, right, lines, methods)
        keep = np.all(change <= atol+rtol*estimate, axis=1)
        idx = bins[keep]
        ratio = ((right[keep]-left[keep])/span[idx])[:, None]
        np.add.at(total, idx, estimate[keep]*ratio)
        np.add.at(error, idx, change[keep, :2]*ratio)
        if keep.all():
            break
        if k == max_refine:
            raise RuntimeError('transmission quadrature did not converge within max_refine')
        a, b = left[~keep], right[~keep]
        panels += len(a)
        if panels > max_panels:
            raise RuntimeError('transmission quadrature exceeds max_panels')
        mid = a+.5*(b-a)
        if np.any((mid == a) | (mid == b)):
            raise RuntimeError('transmission subdivision reached wavenumber resolution')
        left, right = np.r_[a, mid], np.r_[mid, b]
        bins = np.tile(bins[~keep], 2)
    # The integral of optical depth is also available from analytic line
    # probabilities, independently of the nonlinear quadrature.
    if not np.allclose(total[:, 2], optical, rtol=max(5.e-12, rtol), atol=atol):
        raise ArithmeticError('optical depth inconsistent with the integrated line profiles')
    # Preserve the smaller observable at either extreme. The other one
    # can be recovered by subtraction with no catastrophic cancellation.
    transparent = total[:, 1] <= total[:, 0]
    total[transparent, 0] = 1.-total[transparent, 1]
    total[~transparent, 1] = 1.-total[~transparent, 0]
    return total, error, panels


def integrate(edges, centre, sigma, gamma, area, optical, backend, **controls):
    if backend == 'gpu':
        import cupy as xp
        from ._golden_rule_gpu import voigt_profile
    else:
        xp = np
        from scipy.special import voigt_profile
    methods = xp, voigt_profile, [_quadrature(n, xp) for n in (12, 24)]
    result = []
    for c, s, g, a, tau in zip(centre, sigma, gamma, area, optical):
        lines = [x for x in zip(c, s, g, a) if x[-1] > 0.]
        result.append(_integrate(edges, lines, tau, methods, **controls))
    return tuple(map(np.asarray, zip(*result)))
