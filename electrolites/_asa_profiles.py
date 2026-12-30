"""Absorption and coherent Raman paths for displaced harmonic surfaces."""
import numpy as np

from ._population import host
from . import _asa_modes as modes, _vibronic as vib, vibronic


def _correlation(t, excited, k, squeeze, pairs, *, xp=np):
    """Project the propagated ground vacuum onto zero, one and two quanta.

    Diagonal specialization of the Gaussian generating function in _vibronic.
    Each mode has its own overlap determinant and logarithm branch.
    """
    z = xp.exp(-1j*xp.outer(t, excited))
    if squeeze is None:
        u = 1-z
        vacuum = xp.exp(u @ (-.5*k*k))
        linear = u*(k/np.sqrt(2.))
    else:
        h = squeeze
        u = (1-z)/(1-z*h)
        logdet = xp.log1p(-h*h)-xp.log1p(-(z*h)**2)
        vacuum = xp.exp(.5*(logdet.sum(axis=1)-u @ ((1+h)*k*k)))
        linear = u*((1+h)*k/np.sqrt(2.))
    if pairs is None:
        return vacuum[:, None]
    i, j = pairs
    result = xp.empty((len(t), 1+len(k)+len(i)), dtype=complex)
    result[:, 0] = vacuum
    result[:, 1:len(k)+1] = linear
    if len(i):
        quad = linear[:, i]*linear[:, j]
        if squeeze is not None:
            # Frequency changes drive overtones even without displacement.
            quad[:, i == j] += h*(z*z-1)/(1-(z*h)**2)
        result[:, len(k)+1:] = quad/xp.sqrt(1.+(i == j))
    result[:, 1:] *= vacuum[:, None]
    return result


def _response(detuning, ground, excited, k, gamma, sigma, pairs, overlap=None, kt=0., moments=None,
              *, xp=np, return_points=False):
    """Integrate the thermal trace or a block of resolved transition amplitudes."""
    h = None if np.array_equal(ground, excited) else (excited-ground)/(excited+ground)
    stop = 70/(gamma+np.hypot(gamma, np.sqrt(70.)*sigma))
    span = max(abs(detuning))+(2+.5*k @ k)*max(ground.max(), excited.max())+gamma+sigma
    panels = max(4, int(np.ceil(stop*span/16)))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    resolved = isinstance(pairs, modes.Transitions)
    if resolved:
        cols = len(pairs.channels)*pairs.components
        work = max(cols, len(k)) if overlap is None else max(cols, len(pairs.plan[0]), len(k)**2)
    else:
        cols = 1 if pairs is None else 1+len(k)+len(pairs[0])
        work = max(cols, len(k) if overlap is None else 4*len(k)**2)
    if xp is np:
        block = max(1, 65536//work)
    else:
        from . import _asa_gpu

        correlation = _asa_gpu.correlation(ground, excited, k, h, pairs, overlap, kt, moments)
        fourier = _asa_gpu.fourier(detuning)
        nodes, weights = xp.asarray(nodes), xp.asarray(weights)
        block = max(1, min(8192, 262144//work))
    previous = None
    while panels <= 65536:
        width = stop/panels
        value = xp.zeros((len(detuning), cols), dtype=complex)
        for start in range(0, panels, block):
            p = xp.arange(start, min(panels, start+block))
            t = width*(p[:, None]+.5*(1+nodes))
            if xp is not np:
                corr = correlation(t.ravel())
            elif resolved:
                corr = pairs.correlation(t.ravel(), excited, k, overlap)
            elif kt or overlap is not None or moments is not None:
                # Absorption traces over all initial levels analytically, even
                # when the Raman calculation retains a finite thermal ensemble.
                mu, derivative = (np.ones(1), None) if moments is None else moments
                if overlap is None:
                    corr = vibronic._parallel(t.ravel(), ground, k, mu, derivative, kt)
                else:
                    corr = vibronic._mixed(t.ravel(), ground, excited, overlap, mu, derivative, kt)
                corr = corr[:, :1]
            else:
                corr = _correlation(t.ravel(), excited, k, h, pairs)
            damp = xp.exp(-gamma*t-.5*(sigma*t)**2)
            corr *= (.5j*width*vib._WN*damp*weights).reshape(-1, 1)
            if xp is not np:
                fourier(value, t, corr, width)
            elif len(detuning) == 1:
                value[0] += np.exp(1j*detuning[0]*t.ravel()) @ corr
            else:
                value += vibronic._fourier(t, corr, detuning, width, complex_output=True)
        if previous is not None and xp.allclose(value, previous, rtol=1e-9, atol=1e-9):
            return (value, panels*len(nodes)) if return_points else value
        previous = value
        panels *= 2
    raise RuntimeError('resonant quadrature failed to converge within 1048576 points')


def _average(laser, activity, gamma, sigma, xp=np):
    """Average homogeneous intensities over a static Gaussian gap shift."""
    if sigma == 0.:
        return activity(laser)
    if sigma < .1*gamma:
        # A narrow Gaussian is cheaper to integrate directly at each laser.
        nodes, weights = np.polynomial.hermite.hermgauss(12)
        if xp is not np:
            # One nonuniform transform for all twelve shifted scans.
            x = laser+np.sqrt(2.)*sigma*nodes[:, None]
            values = activity(x.ravel()).reshape(len(nodes), -1)
            return (xp.asarray(weights/np.sqrt(np.pi)) @ values).reshape(len(laser), -1)
        return sum(w*activity(laser+np.sqrt(2.)*sigma*z)
                   for z, w in zip(nodes, weights))/np.sqrt(np.pi)
    lo, hi = laser[0]-8*sigma, laser[-1]+8*sigma
    count = int(np.ceil((hi-lo)/min(gamma/5, sigma/2)))+1
    if count > 1048576:
        raise ValueError('narrow widths require a smaller laser range or fewer separated windows')
    x = np.linspace(lo, hi, count)
    values = activity(x)
    x, laser = xp.asarray(x), xp.asarray(laser)
    out = xp.empty((len(laser), values.shape[1]))
    block = max(1, 1048576//count)
    for start in range(0, len(laser), block):
        sl = slice(start, start+block)
        kernel = xp.exp(-.5*((laser[sl, None]-x)/sigma)**2)
        out[sl] = (kernel @ values)/kernel.sum(axis=1, keepdims=True)
    return out


def _tensor_power(a, tensor):
    """Ordered outgoing/incoming axes. The overall factor of 12 is applied later."""
    def norm2(x):
        return (abs(x)**2).sum(axis=(-2, -1))

    if tensor == 'norm':
        return norm2(a)
    # 90 degree scattering, perpendicular incidence, both outgoing
    # polarizations. The antisymmetric part survives the angular average.
    transpose = a.swapaxes(-2, -1)
    trace = a.trace(axis1=-2, axis2=-1)
    value = abs(trace)**2+7*norm2((a+transpose)/2)
    if tensor == 'isotropic':
        value += 5*norm2((a-transpose)/2)
    return value/8


def _coherent(amplitudes, directions, tensor, xp=np):
    """Sum dipole dyadics before contracting with the scattering observable."""
    a = amplitudes if isinstance(amplitudes, xp.ndarray) else xp.stack(amplitudes)
    if directions is None:
        return _tensor_power(a.sum(axis=0), tensor)
    total = xp.zeros(a.shape[1:], dtype=float)
    for i in range(3):
        for j in range(i, 3):
            w = directions[:, i]*directions[:, j]
            if w.any():
                total += (1. if i == j else 2.)*abs(xp.einsum('s,slb->lb', xp.asarray(w), a))**2
    if tensor != 'norm':
        # (45 |tr(alpha)/3|^2 + 7 anisotropy^2)/12 for a symmetric tensor.
        total = (7*total+abs(a.sum(axis=0))**2)/8
    return total


def _powers(response, laser, direction, gamma, sigma, tensor, shared, xp=np):
    """Average intensities within each initial/final pair before summing levels."""
    def strength(a):
        return _tensor_power(a, tensor) if direction is None else abs(a)**2

    if shared:
        def activity(x):
            amps = xp.stack([response(a, x, 0.) for a in range(len(gamma))])
            return xp.column_stack((_coherent(amps, direction, tensor, xp), strength(amps).sum(axis=0)))

        averaged = _average(laser, activity, gamma.min(), sigma[0], xp)
        return xp.split(averaged, 2, axis=1)

    means = []
    diagonal = variance = 0.
    for a, (g, s) in enumerate(zip(gamma, sigma)):
        if s == 0. or len(gamma) > 1:
            mean = response(a, laser, s)
            means.append(mean)
        if s == 0.:
            power = strength(mean)
        else:
            power = _average(laser, lambda x: strength(response(a, x, 0.)), g, s, xp)
            if len(gamma) > 1:
                # Round-off in the difference of nearly equal powers can be negative.
                variance += xp.maximum(power-strength(mean), 0.)
        diagonal += power
    total = diagonal if len(gamma) == 1 else variance+_coherent(means, direction, tensor, xp)
    return total, diagonal


def calculate(grid, laser, ground, excited, k, e00, mu, direction, gamma, sigma,
              pairs, tensor, disorder, rotation, kt, paths, ensemble, moments, backend='cpu'):
    """Absorption columns and orientationally contracted Raman intensities."""
    xp = np
    if backend == 'gpu':
        import cupy as xp
    components = xp.empty((len(grid), len(e00)))
    shared = disorder == 'shared' and len(e00) > 1 and sigma[0] > 0.
    overlaps, cached = [], {}
    for a, (g, s) in enumerate(zip(gamma, sigma)):
        # The original parallel 0 K model can transform both scans together.
        together = (pairs is not None and paths is None and not shared
                    and (s == 0. or len(e00) > 1) and np.array_equal(laser, grid))
        overlap = None
        mixed = not np.array_equal(ground, excited[a])
        if rotation is not None or (mixed and (kt or paths is not None or moments is not None)):
            j = np.eye(len(k[a])) if rotation is None else rotation[a]
            overlap = vib._overlap(ground, excited[a], j, k[a], False)
        v = _response(grid-e00[a], ground, excited[a], k[a], g, s,
                      pairs if together else None, overlap, kt, None if moments is None else moments[a], xp=xp)
        if moments is None:
            v *= mu[a]**2
        elif paths is not None and overlap is None:
            # The absorption trace has a fast parallel form. The two Raman
            # vertices need matrix elements between general oscillator levels.
            overlap = vib._overlap(ground, excited[a], np.eye(len(ground)), k[a], False)
        components[:, a] = xp.maximum(v[:, 0].imag, 0.)
        if together:
            cached[a] = v[:, 1:]
        overlaps.append(overlap)
    components *= (xp.asarray(grid)*vibronic._EPS*vibronic._OSC/(np.pi*vib._WN))[:, None]
    if pairs is None:
        return host(components), None, None

    def powers(blocks):
        def response(a, x, width):
            if a in cached and x is laser and width == sigma[a]:
                return cached[a]
            v = _response(x-e00[a], ground, excited[a], k[a], gamma[a], width, blocks[a], overlaps[a], xp=xp)
            if moments is not None:
                return v.reshape(len(x), -1, 3, 3)
            return (v[:, 1:] if paths is None else v)*mu[a]**2

        return _powers(response, laser, direction if moments is None else None, gamma, sigma, tensor, shared, xp)

    if paths is None:
        total, diagonal = powers([pairs]*len(e00))
    else:
        total = xp.zeros((len(laser), len(paths)))
        diagonal = xp.zeros_like(total)
        for _, channels, blocks in modes.blocks(ground, paths, ensemble, kt, len(e00), moments,
                                                 batch_scale=1 if xp is np else 8):
            values, diag = powers(blocks)
            if xp is np:
                np.add.at(total.T, channels, values.T)
                np.add.at(diagonal.T, channels, diag.T)
            else:
                # Each level repeats the same ordered, unique channel indices.
                # Reduce levels first to avoid conflicting device scatter writes.
                shape = (len(laser), len(blocks[0].levels), len(blocks[0].paths))
                idx = xp.asarray(channels[:shape[-1]])
                total[:, idx] += values.reshape(shape).sum(axis=1)
                diagonal[:, idx] += diag.reshape(shape).sum(axis=1)
    return host(components), host(12*total), host(12*diagonal)
