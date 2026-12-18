"""Absorption and coherent Raman paths for displaced harmonic surfaces."""
import numpy as np

from . import _asa_modes as modes, _vibronic as vib, vibronic


def _correlation(t, excited, k, squeeze, pairs):
    """Project the propagated ground vacuum onto zero, one and two quanta.

    Diagonal specialization of the Gaussian generating function in _vibronic.
    Each mode has its own overlap determinant and logarithm branch.
    """
    z = np.exp(-1j*np.outer(t, excited))
    if squeeze is None:
        u = 1-z
        vacuum = np.exp(u @ (-.5*k*k))
        linear = u*(k/np.sqrt(2.))
    else:
        h = squeeze
        u = (1-z)/(1-z*h)
        logdet = np.log1p(-h*h)-np.log1p(-(z*h)**2)
        vacuum = np.exp(.5*(logdet.sum(axis=1)-u @ ((1+h)*k*k)))
        linear = u*((1+h)*k/np.sqrt(2.))
    if pairs is None:
        return vacuum[:, None]
    i, j = pairs
    result = np.empty((len(t), 1+len(k)+len(i)), dtype=complex)
    result[:, 0] = vacuum
    result[:, 1:len(k)+1] = linear
    if len(i):
        quad = linear[:, i]*linear[:, j]
        if squeeze is not None:
            # Frequency changes drive overtones even without displacement.
            quad[:, i == j] += h*(z*z-1)/(1-(z*h)**2)
        result[:, len(k)+1:] = quad/np.sqrt(1.+(i == j))
    result[:, 1:] *= vacuum[:, None]
    return result


def _response(detuning, ground, excited, k, gamma, sigma, pairs, overlap=None, kt=0.):
    """Integrate the thermal trace or a block of resolved transition amplitudes."""
    h = None if np.array_equal(ground, excited) else (excited-ground)/(excited+ground)
    stop = 70/(gamma+np.hypot(gamma, np.sqrt(70.)*sigma))
    span = max(abs(detuning))+(2+.5*k @ k)*max(ground.max(), excited.max())+gamma+sigma
    panels = max(4, int(np.ceil(stop*span/16)))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    resolved = isinstance(pairs, modes.Transitions)
    if resolved:
        cols = len(pairs.channels)
        work = max(cols, len(k)) if overlap is None else max(cols, len(pairs.plan[0]), len(k)**2)
    else:
        cols = 1 if pairs is None else 1+len(k)+len(pairs[0])
        work = max(cols, len(k) if overlap is None else 4*len(k)**2)
    block = max(1, 65536//work)
    previous = None
    while panels <= 65536:
        width = stop/panels
        value = np.zeros((len(detuning), cols), dtype=complex)
        for start in range(0, panels, block):
            p = np.arange(start, min(panels, start+block))
            t = width*(p[:, None]+.5*(1+nodes))
            if resolved:
                corr = pairs.correlation(t.ravel(), excited, k, overlap)
            elif kt or overlap is not None:
                # Absorption traces over all initial levels analytically, even
                # when the Raman calculation retains a finite thermal ensemble.
                if overlap is None:
                    corr = vibronic._parallel(t.ravel(), ground, k, np.ones(1), None, kt)
                else:
                    corr = vibronic._mixed(t.ravel(), ground, excited, overlap, np.ones(1), None, kt)
                corr = corr[:, :1]
            else:
                corr = _correlation(t.ravel(), excited, k, h, pairs)
            damp = np.exp(-gamma*t-.5*(sigma*t)**2)
            corr *= (.5j*width*vib._WN*damp*weights).reshape(-1, 1)
            if len(detuning) == 1:
                value[0] += np.exp(1j*detuning[0]*t.ravel()) @ corr
            else:
                value += vibronic._fourier(t, corr, detuning, width, complex_output=True)
        if previous is not None and np.allclose(value, previous, rtol=1e-9, atol=1e-9):
            return value
        previous = value
        panels *= 2
    raise RuntimeError('ASA quadrature failed to converge within 1048576 points')


def _average(laser, activity, gamma, sigma):
    """Average homogeneous intensities over a static Gaussian gap shift."""
    if sigma == 0.:
        return activity(laser)
    if sigma < .1*gamma:
        # A narrow Gaussian is cheaper to integrate directly at each laser.
        nodes, weights = np.polynomial.hermite.hermgauss(12)
        return sum(w*activity(laser+np.sqrt(2.)*sigma*z)
                   for z, w in zip(nodes, weights))/np.sqrt(np.pi)
    lo, hi = laser[0]-8*sigma, laser[-1]+8*sigma
    count = int(np.ceil((hi-lo)/min(gamma/5, sigma/2)))+1
    if count > 1048576:
        raise ValueError('narrow widths require a smaller laser range or fewer separated windows')
    x = np.linspace(lo, hi, count)
    values = activity(x)
    out = np.empty((len(laser), values.shape[1]))
    block = max(1, 1048576//count)
    for start in range(0, len(laser), block):
        sl = slice(start, start+block)
        kernel = np.exp(-.5*((laser[sl, None]-x)/sigma)**2)
        out[sl] = (kernel @ values)/kernel.sum(axis=1, keepdims=True)
    return out


def _coherent(amplitudes, directions, tensor):
    """Sum dipole dyadics before contracting with the scattering observable."""
    a = np.asarray(amplitudes)
    total = np.zeros(a.shape[1:], dtype=float)
    for i in range(3):
        for j in range(i, 3):
            w = directions[:, i]*directions[:, j]
            if w.any():
                total += (1. if i == j else 2.)*abs(np.einsum('s,slb->lb', w, a))**2
    if tensor == 'isotropic':
        # (45 |tr(alpha)/3|^2 + 7 anisotropy^2)/12 for a symmetric tensor.
        total = (7*total+abs(a.sum(axis=0))**2)/8
    return total


def _powers(response, laser, direction, gamma, sigma, tensor, shared):
    """Average intensities within each initial/final pair before summing levels."""
    if shared:
        def activity(x):
            amps = np.array([response(a, x, 0.) for a in range(len(gamma))])
            return np.column_stack((_coherent(amps, direction, tensor), (abs(amps)**2).sum(axis=0)))

        averaged = _average(laser, activity, gamma.min(), sigma[0])
        return np.split(averaged, 2, axis=1)

    means = []
    diagonal = variance = 0.
    for a, (g, s) in enumerate(zip(gamma, sigma)):
        if s == 0. or len(gamma) > 1:
            mean = response(a, laser, s)
            means.append(mean)
        if s == 0.:
            power = abs(mean)**2
        else:
            power = _average(laser, lambda x: abs(response(a, x, 0.))**2, g, s)
            if len(gamma) > 1:
                # Round-off in the difference of nearly equal powers can be negative.
                variance += np.maximum(power-abs(mean)**2, 0.)
        diagonal += power
    total = diagonal if len(gamma) == 1 else variance+_coherent(means, direction, tensor)
    return total, diagonal


def calculate(grid, laser, ground, excited, k, e00, mu, direction, gamma, sigma,
              pairs, tensor, disorder, rotation, kt, paths, ensemble):
    """Absorption columns and orientationally contracted Raman intensities."""
    components = np.empty((len(grid), len(e00)))
    shared = disorder == 'shared' and len(e00) > 1 and sigma[0] > 0.
    overlaps, cached = [], {}
    for a, (g, s) in enumerate(zip(gamma, sigma)):
        # The original parallel 0 K model can transform both scans together.
        together = (pairs is not None and paths is None and not shared
                    and (s == 0. or len(e00) > 1) and np.array_equal(laser, grid))
        overlap = None
        if rotation is not None or ((kt or paths is not None) and not np.array_equal(ground, excited[a])):
            j = np.eye(len(k[a])) if rotation is None else rotation[a]
            overlap = vib._overlap(ground, excited[a], j, k[a], False)
        v = _response(grid-e00[a], ground, excited[a], k[a], g, s,
                      pairs if together else None, overlap, kt)*mu[a]**2
        components[:, a] = np.maximum(v[:, 0].imag, 0.)
        if together:
            cached[a] = v[:, 1:]
        overlaps.append(overlap)
    components *= (grid*vibronic._EPS*vibronic._OSC/(np.pi*vib._WN))[:, None]
    if pairs is None:
        return components, None, None

    def powers(block):
        def response(a, x, width):
            if a in cached and x is laser and width == sigma[a]:
                return cached[a]
            v = _response(x-e00[a], ground, excited[a], k[a], gamma[a], width, block, overlaps[a])
            return (v[:, 1:] if paths is None else v)*mu[a]**2

        return _powers(response, laser, direction, gamma, sigma, tensor, shared)

    if paths is None:
        total, diagonal = powers(pairs)
    else:
        levels, population, _ = ensemble
        total = np.zeros((len(laser), len(paths)))
        diagonal = np.zeros_like(total)
        batch = max(1, 256//len(paths))
        for start in range(0, len(levels), batch):
            sl = slice(start, start+batch)
            block = modes.Transitions(ground, paths, levels[sl], population[sl], kt)
            values, diag = powers(block)
            np.add.at(total.T, block.channels, values.T)
            np.add.at(diagonal.T, block.channels, diag.T)
    return components, 12*total, 12*diagonal
