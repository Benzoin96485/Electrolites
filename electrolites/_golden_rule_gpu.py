"""CUDA time correlations and reductions for harmonic golden-rule rates."""
import cupy as cp
import numpy as np

from ._golden_rule import _estimate, _FAILURE, _PANEL_LIMIT
from ._vibronic_gpu import _gaussian


def _parallel(freq, q, k, constant, linear, momentum, shifts):
    """Factor the real-time phases out of the column-specific Gaussian shifts.

    At t-ih, z = a exp(iwt) and w = b exp(-iwt). Expand around t=0
    to avoid subtracting the large thermal normalization in each sample.
    One matrix product evaluates the vacuum, both vertices and covariance.
    """
    x = freq[:, None]*shifts
    q = q[:, None]
    a, b = np.exp(x), q*np.exp(-x)
    da, db = np.expm1(x), q*np.expm1(-x)
    scale = .5/(1.-q)
    k = k[:, None]
    s = scale*k*k
    base = ((da+db)*s).sum(axis=0)
    weights = np.vstack((a*s, b*s))
    if linear is not None:
        if momentum:
            mean = (da+db)*k*scale
        else:
            mean = k*(1.+(da-db)*scale)
        moment = constant+(mean*linear).sum(axis=0)
        slope = k*scale*linear
        vertex = np.vstack((a*slope, (b if momentum else -b)*slope))
        metric = scale*abs(linear)**2
        connected = np.vstack((a*metric, b*metric))
        base = np.concatenate((base, moment, moment.conj(), ((a+b)*metric).sum(axis=0)))
        weights = np.hstack((weights, vertex, vertex.conj(), connected))
    else:
        strength = cp.asarray(abs(constant)**2)
    freq, base, weights = map(cp.asarray, (freq, base, weights))

    def evaluate(t, exponent):
        delta = cp.exp(1j*cp.outer(t, freq))-1.
        values = base+cp.hstack((delta, delta.conj())) @ weights
        if linear is None:
            return cp.exp(exponent+values)*strength
        vacuum, ket, bra, cov = cp.hsplit(values, 4)
        return cp.exp(exponent+vacuum)*(ket*bra+cov)

    return evaluate


def _mixed(final, initial, q, overlap, constant, linear, momentum):
    """Two-leg Gaussian with thermal factors on the initial leg only."""
    a2, cross, d2, a, b, log_c2 = overlap
    matrix = cp.asarray(np.block([[a2, cross], [cross.T, d2]]))
    bias = cp.asarray(np.r_[a, b])
    frequency = cp.asarray(np.r_[final, -initial])
    log_c2 += np.log1p(-q).sum()
    q = cp.asarray(q)
    if linear is None:
        strength = cp.asarray(abs(constant)**2)
    else:
        sign = -1. if momentum else 1.
        offset = cp.asarray(constant+sign*(a @ linear)/np.sqrt(2.))
        basis = np.vstack((np.eye(len(a))+sign*a2, sign*cross.T))
        coeff = cp.asarray(basis @ linear/np.sqrt(2.))
        # Conjugate the electronic coefficients only. Flattening the
        # two oscillator axes preserves interference between modes.
        bra = coeff.conj()
        metric = (bra[:, None, :]*coeff[None, :, :]).reshape(-1, len(constant))

    def evaluate(t, exponent):
        z = cp.exp(1j*cp.outer(t, frequency))
        z[:, len(final):] *= q
        vacuum, mean, minus, plus = _gaussian(z, matrix, bias, log_c2)
        if linear is None:
            return vacuum[:, None]*cp.exp(exponent)*strength
        cov = .5*(minus+plus)*z[:, None, :]
        product = (offset+mean @ coeff)*(offset.conj()+mean @ bra)
        return vacuum[:, None]*cp.exp(exponent)*(product+cov.reshape(len(t), -1) @ metric)

    return evaluate


def _sum(evaluate, gap, shifts, gamma, sigma, stop, panels, time_block, rule):
    """Refine without transferring time arrays or intermediate rates."""
    nodes, weights = rule
    # Translation is only used when gamma=0.
    bias = cp.asarray(.5*(sigma*shifts)**2-gap*shifts)
    slope = cp.asarray(gamma+1j*(gap-sigma**2*shifts))
    old = None
    while panels <= _PANEL_LIMIT:
        width = stop/panels
        total = cp.zeros((2, len(gap)))
        for start in range(0, panels*16, time_block):
            i = cp.arange(start, min(panels*16, start+time_block))
            t = width*(i//16+.5*(1.+nodes[i % 16]))
            exponent = bias-t[:, None]*slope-.5*(sigma*t[:, None])**2
            values = evaluate(t, exponent).real*((width/(2*np.pi))*weights[i % 16])[:, None]
            total[0] += values.sum(axis=0)
            total[1] += abs(values).sum(axis=0)
        integral, magnitude = total
        if old is not None:
            estimate = _estimate(integral, old, magnitude, cp)
            if estimate is not None:
                return (*estimate, panels*16)
        old = integral
        panels *= 2
    raise RuntimeError(_FAILURE)


def integrate(modes, gaps, q, gamma, sigma, constant, linear, momentum, shifts, stop, panels):
    """Batch channels sharing the same initial panel count, including split IC levels."""
    final, initial, k, overlap = modes
    n = len(k)
    # Bound the static matrix of vertex products and each time-dependent
    # oscillator matrix to about 64 MiB, independently of the channel count.
    size = 8*n if overlap is None else 4*n*n
    columns = max(1, 4194304//size)
    rule = tuple(map(cp.asarray, np.polynomial.legendre.leggauss(16)))
    output = cp.empty((2, len(gaps)))
    points = 0
    for count in np.unique(panels):
        members = np.flatnonzero(panels == count)
        for start in range(0, len(members), columns):
            idx = members[start:start+columns]
            d = None if linear is None else linear[:, idx]
            if overlap is None:
                evaluate = _parallel(final, q, k, constant[idx], d, momentum, shifts[idx])
            else:
                evaluate = _mixed(final, initial, q, overlap, constant[idx], d, momentum)
            block = max(1, 4194304//max(size, 4*len(idx)))
            val, err, samples = _sum(evaluate, gaps[idx], shifts[idx], gamma, sigma,
                                     stop, int(count), block, rule)
            output[:, cp.asarray(idx)] = cp.stack((val, err))
            points += samples*len(np.unique(gaps[idx]))
    values, errors = output.get()
    return values, errors, points


# For the finite oscillator basis, evaluate the normalized Voigt function
# without a host matrix of eigenvalue differences. Near the real axis the
# shifted integral is for F(a+ib)-F(a), with Re F(a)=exp(-a^2). Thus a
# tiny Lorentzian wing is proportional to b instead of the difference
# of nearly equal O(1) terms. See docs/M3_NONRADIATIVE_GPU.md.
_convolution = cp.ElementwiseKernel(
    'float64 x, float64 sigma, float64 gamma, raw float64 nodes, '
    'raw float64 weights, raw float64 cosine, raw float64 sine',
    'float64 value', r"""
    const double scale = fmax(fabs(x), gamma);
    double sum = 0.;
    if (gamma / sigma >= sqrt(2.) || fabs(x) / sigma > 64.) {
        const double g = gamma / scale, a = x / scale, width = sqrt(2.) * (sigma / scale);
        for (int j = 0; j < 129; ++j) {
            const double y = a - width*nodes[j];
            sum += weights[j] / (y*y + g*g);
        }
        value = (g * sum) / scale;
    } else {
        const double a = (x/sigma) / sqrt(2.), b = (gamma/sigma) / sqrt(2.);
        const double h = 1. + b;
        for (int j = 0; j < 129; ++j) {
            const double y = a - nodes[j];
            sum += ((y*y - h)*cosine[j] + y*(1.+h)*sine[j]) / ((y*y+1.)*(y*y+h*h));
        }
        value = ((exp(-a*a) + b*sum) / sqrt(2.*M_PI)) / sigma;
    }
    """, 'ic_voigt')


def voigt_profile(delta, sigma, gamma):
    """Voigt broadening in inverse wavenumbers, including either pure profile."""
    if sigma == 0.:
        radius = cp.hypot(delta, gamma)
        return (gamma/radius)/np.pi/radius
    if gamma == 0.:
        return (cp.exp(-.5*(delta/sigma)**2)/np.sqrt(2.*np.pi))/sigma
    t = np.arange(-64., 65.)/8.
    w = np.exp(-t*t)/(8.*np.pi)
    shifted = np.e*w
    table = (t, w/np.sqrt(np.pi), shifted*np.cos(2.*t), shifted*np.sin(2.*t))
    return _convolution(delta, sigma, gamma, *map(cp.asarray, table))
