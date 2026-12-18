"""Small independent oscillator sums for the ASA frequency and interference tests."""
import numpy as np
from pyscf.data import nist
from scipy.special import eval_hermite, factorial, voigt_profile, wofz


def _oscillator(f, fe, k, n):
    """Three ground levels against n excited levels by Gauss-Hermite integration."""
    # Complete the square for exp[-(x^2 + r (x-k)^2)/2].
    r = fe/f
    y, w = np.polynomial.hermite.hermgauss(n+4)
    x = np.sqrt(2/(1+r))*y + r*k/(1+r)
    w *= np.sqrt(2/(1+r)/np.pi)*r**.25*np.exp(-.5*k*k*r/(1+r))

    def psi(q, levels):
        j = np.arange(levels)[:, None]
        return eval_hermite(j, q)/np.sqrt(2.**j*factorial(j))

    return (psi(x, 3)*w) @ psi(np.sqrt(r)*(x-k), n).T


def _poles(f, fe, k, gap, mu, n):
    overlaps = [_oscillator(g, e, d, n) for g, e, d in zip(f, fe, k)]
    quanta = np.indices((n,)*len(k)).reshape(len(k), -1)
    energy = gap+fe @ quanta
    occupancy = np.array([a[:, q] for a, q in zip(overlaps, quanta)])
    patterns = np.eye(len(f), dtype=int)
    i, j = np.triu_indices(len(f))
    final = np.vstack([np.zeros(len(f), int), patterns, patterns[i]+patterns[j]])
    weights = occupancy[np.arange(len(f)), final].prod(axis=1).T
    weights *= weights[:, :1].copy()*mu**2
    keep = abs(weights).max(axis=1) > 1e-17
    return energy[keep], weights[keep]


def _mean(e, x, g, s):
    if not s:
        return 1/(e-x[:, None]-1j*g)
    return 1j*np.sqrt(np.pi/2)/s*wofz((x[:, None]-e+1j*g)/(np.sqrt(2)*s))


def _product(a, b, common):
    """Average Re(A B*) analytically for two pole lists with real numerators."""
    ea, ga, ca, ma = a
    eb, gb, cb, mb = b
    if not common:
        return ((ma @ ca)*(mb @ cb).conj()).real
    # 1/(a b*) = (1/a - 1/b*)/(b* - a). The common random gap
    # cancels from the difference in the denominator.
    inv = 1/(eb[None, :]-ea[:, None]+1j*(ga+gb))
    return (ma @ (ca*(inv @ cb)) - mb.conj() @ (cb*(inv.T @ ca))).real


def reference(frequency, displacement, e00, dipole, *, grid, laser, gamma, sigma,
              direction, excited_frequency=None, tensor='norm', disorder='independent',
              levels=24):
    """Direct transition sums through order two for small sets of parallel modes.

    Inputs have explicit state axes. Returns unscaled absorption, physical
    Raman profiles, and the diagnostic with a homogeneous cross term.
    """
    f = np.asarray(frequency)
    if len(f) > 2:
        raise ValueError('explicit sums are limited to one or two modes')
    k, energies = np.asarray(displacement), np.asarray(e00)
    fe = np.broadcast_to(f if excited_frequency is None else excited_frequency, k.shape)
    unit = np.asarray(direction)/np.linalg.norm(direction, axis=1)[:, None]
    data = []
    bare = []
    absorption = np.zeros_like(grid, dtype=float)
    for i, (g, s) in enumerate(zip(gamma, sigma)):
        e, c = _poles(f, fe[i], k[i], energies[i], dipole[i], levels)
        absorption += voigt_profile(grid[:, None]-e, s, g) @ c[:, 0]
        data.append((e, g, c[:, 1:], _mean(e, laser, g, s)))
        bare.append(_mean(e, laser, g, 0.) @ c[:, 1:])
    diagonal = sum(_product(a, a, True) for a in data)
    total = diagonal.copy()
    diagnostic = diagonal.copy()
    for i, a in enumerate(data):
        for j in range(i):
            w = (unit[i] @ unit[j])**2
            if tensor == 'isotropic':
                w = (1+7*w)/8
            total += 2*w*_product(a, data[j], disorder == 'shared')
            diagnostic += 2*w*(bare[i]*bare[j].conj()).real
    i, j = np.triu_indices(len(f))
    shift = np.r_[f, f[i]+f[j]]
    wn = nist.HARTREE2WAVENUMBER
    photons = 12*laser[:, None]*np.maximum(laser[:, None]-shift, 0.)**3/wn**2
    eps = 2*np.pi*nist.ALPHA**2*nist.BOHR_SI*nist.AVOGADRO/(30*np.log(10.)*wn)
    return dict(absorption=eps*grid*absorption, raman=photons*total,
                diagonal=photons*diagonal, unbroadened_cross=photons*diagnostic)


def synthetic(disorder, tensor):
    """Fit unequal curvatures and interfering dipoles to an independent pole sum."""
    from electrolites import asa

    grid = np.linspace(15900., 22800., 151)
    laser = np.linspace(16120., 22600., 109)
    sigma = np.array([135., 135. if disorder == 'shared' else 180.])
    opts = dict(frequency=[685., 1125.], e00=np.array([18200., 19100.]),
                displacement=np.array([[.92, .75], [-.74, 1.08]]),
                excited_frequency=np.array([[760., 990.], [610., 1215.]]),
                gamma=np.array([150., 185.]), sigma=sigma, dipole=np.array([.82, .69]),
                direction=np.array([[1., 0., 0.], [.6, .8, 0.]]),
                grid=grid, laser=laser, disorder=disorder, tensor=tensor)
    coarse = reference(**opts, levels=18)
    data = reference(**opts, levels=26)
    observed = asa.profiles(**opts, order=2)
    params = ('e00', 'dipole', 'displacement', 'gamma', 'sigma', 'excited_frequency')
    start = dict(zip(params, (opts['e00']+32., opts['dipole']*.94, opts['displacement']*.9,
                              opts['gamma']*1.09, opts['sigma']*.94, opts['excited_frequency']*1.01)))
    ga = np.arange(len(grid)) % 3 == 1
    gr = np.arange(len(laser)) % 3 == 1
    fit = asa.fit_profiles(**dict(opts, **start), order=2, absorption=data['absorption'],
                           raman=data['raman'], weights=~ga, raman_weights=~gr[:, None])
    out = dict(disorder=disorder, tensor=tensor, nfev=fit['nfev'], rank=fit['rank'],
               nvar=len(fit['variables']), converged=fit['converged'], cost=fit['cost'])
    for name, withheld in [('absorption', ga), ('raman', gr)]:
        peak = data[name].max()
        out['truncation_'+name] = float(abs(coarse[name]-data[name]).max()/peak)
        out[name] = float(abs(observed[name]-data[name]).max()/peak)
        out['fit_'+name] = float(abs(fit[name]-data[name])[withheld].max()/peak)
    for key in params:
        out[key+'_absolute'] = float(abs(fit[key]-opts[key]).max())
    return out


if __name__ == '__main__':
    import json
    for disorder in ('independent', 'shared'):
        for tensor in ('norm', 'isotropic'):
            print(json.dumps(synthetic(disorder, tensor), allow_nan=False), flush=True)
