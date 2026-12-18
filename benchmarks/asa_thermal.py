"""Independent coordinate integrals and thermal Kramers-Heisenberg sums for small models."""
import itertools
import json

import numpy as np
from pyscf.data import nist
from scipy.special import eval_hermite, factorial, voigt_profile

from .asa_poles import _mean, _product


def _quadrature(f, fe, k, j, ground, excited, moment=None):
    """Integrate normalized oscillator wavefunctions directly in ground coordinates."""
    n = len(f)
    transform = np.sqrt(fe[:, None]/f)*np.linalg.inv(j)
    a = transform.T @ transform
    h = np.eye(n)+a
    center = np.linalg.solve(h, a @ k)
    offset = transform @ (center-k)
    # A product of two Gaussians times a polynomial of known total degree.
    degree = int(ground.sum(axis=1).max()+excited.sum(axis=1).max())+int(moment is not None)
    x, w = np.polynomial.hermite.hermgauss(degree//2+2)
    indices = np.indices((len(x),)*n).reshape(n, -1)
    u = center[:, None]+np.linalg.solve(np.linalg.cholesky(h).T, np.sqrt(2.)*x[indices])
    v = transform @ (u-k[:, None])
    weights = np.prod(w[indices], axis=0)*(2/np.pi)**(n/2)
    weights *= np.sqrt(abs(np.linalg.det(transform))/np.linalg.det(h))
    weights *= np.exp(-.5*(center @ center+offset @ offset))

    def polynomials(q, levels):
        m = np.arange(levels.max()+1)[:, None, None]
        p = eval_hermite(m, q)/np.sqrt(2.**m*factorial(m))
        return p[levels, np.arange(n)].prod(axis=1)

    left = polynomials(u, ground)*weights
    right = polynomials(v, excited).T
    if moment is None:
        return left @ right
    mu, derivative, center = moment
    field = mu+(u.T-center) @ derivative
    return np.stack([(left*component) @ right for component in field.T], axis=-1)


def _polarizations(a, tensor):
    """Integrate the polarized intensities without tensor invariants."""
    if tensor == 'norm':
        return a.reshape(*a.shape[:2], 9)
    if tensor == 'symmetric':
        a = (a+a.swapaxes(-2, -1))/2
    # The icosahedron integrates spherical quartics exactly. Opposite
    # incident polarizations coincide. Average the unanalysed transverse
    # channel over azimuth around each incident polarization.
    phi = (1+np.sqrt(5))/2
    axes = np.array([np.roll([0., s, phi], i) for i in range(3) for s in (-1., 1.)])
    axes /= np.sqrt(1+phi**2)
    scattered = a @ axes.T
    parallel = np.einsum('...ij,ji->...j', scattered, axes)
    return np.concatenate((parallel, scattered.reshape(*a.shape[:2], -1)), axis=-1)*np.sqrt(15/48)


def _initial(freq, kt, tail):
    """Independent rectangular enumeration with a weight floor."""
    if not kt:
        return np.zeros((1, len(freq)), dtype=int), np.ones(1)
    limits = np.ceil(-np.log(tail)*kt/freq).astype(int)
    initial = np.indices(tuple(limits+1)).reshape(len(freq), -1).T
    p = np.exp(-(initial @ freq)/kt)*np.prod(1-np.exp(-freq/kt))
    return initial[p >= tail], p[p >= tail]


def reference(frequency, displacement, e00, dipole, *, grid, laser, gamma, sigma,
              direction, excited_frequency, duschinsky, temperature, disorder, tensor,
              levels=24, tail=1e-13, dipole_derivative=None, dipole_origin='ground'):
    """Sum all signed inelastic channels through order two on one or two modes.

    The benchmark inputs specify explicit state axes and full J matrices.
    The finite intermediate basis and the rectangular initial enumeration
    are both independent of the time-domain implementation.
    """
    f = np.asarray(frequency)
    n = len(f)
    if n not in (1, 2):
        raise ValueError('direct reference limited to one or two modes')
    wn = nist.HARTREE2WAVENUMBER
    kt = nist.BOLTZMANN*wn*temperature/nist.HARTREE2J
    initial, probabilities = _initial(f, kt, tail)
    delta = np.array([x for x in itertools.product(range(-2, 3), repeat=n)
                      if sum(map(abs, x)) <= 2 and np.dot(f, x) != 0.])
    final = initial[:, None, :]+delta
    valid = (final >= 0).all(axis=2)
    needed = np.unique(np.vstack((initial, final[valid])), axis=0)
    index = {tuple(row): i for i, row in enumerate(needed)}
    quanta = np.indices((levels,)*n).reshape(n, -1).T
    unit = np.asarray(direction)/np.linalg.norm(direction, axis=1)[:, None]
    tables = []
    for s, fe in enumerate(excited_frequency):
        moment = None
        if dipole_derivative is not None:
            origin = displacement[s] if dipole_origin == 'excited' else 0.
            moment = dipole[s]*unit[s], dipole_derivative[s], origin
        fc = _quadrature(f, fe, displacement[s], duschinsky[s], needed, quanta, moment)
        tables.append((e00[s]+quanta @ fe, fc*dipole[s] if moment is None else fc))
    total = np.zeros((len(laser), len(delta)))
    diagonal = np.zeros_like(total)
    absorption = np.zeros(len(grid))
    for i, (occupation, p) in enumerate(zip(initial, probabilities)):
        active = valid[i]
        dest = [index[tuple(v)] for v in final[i, active]]
        poles = []
        for s, (energy, overlaps) in enumerate(tables):
            c = overlaps[index[tuple(occupation)]]
            e = energy-occupation @ f
            g, w = gamma[s], sigma[s]
            if dipole_derivative is None:
                intensity = c*c
                numerators = (overlaps[dest]*c).T
            else:
                intensity = (c*c).sum(axis=1)
                dyads = np.einsum('fvi,vj->vfij', overlaps[dest], c)
                numerators = _polarizations(dyads, tensor).reshape(len(e), -1)
            absorption += p*(voigt_profile(grid[:, None]-e, w, g) @ intensity)
            keep = abs(numerators).max(axis=1) > 1e-17
            poles.append((e[keep], g, numerators[keep], _mean(e[keep], laser, g, w)))
        def product(a, b, common):
            y = _product(a, b, common)
            return y.reshape(len(laser), len(dest), -1).sum(axis=2)

        d = sum(product(a, a, sigma[s] > 0.) for s, a in enumerate(poles))
        diagonal[:, active] += p*d
        for s, a in enumerate(poles):
            for r in range(s):
                w = 1.
                if dipole_derivative is None:
                    w = (unit[s] @ unit[r])**2
                    if tensor != 'norm':
                        w = (1+7*w)/8
                d += 2*w*product(a, poles[r], disorder == 'shared' and sigma[s] > 0.)
        total[:, active] += p*d
    photons = 12*laser[:, None]*np.maximum(laser[:, None]-delta @ f, 0.)**3/wn**2
    eps = 2*np.pi*nist.ALPHA**2*nist.BOHR_SI*nist.AVOGADRO/(30*np.log(10.)*wn)
    return dict(quanta_change=delta, absorption=eps*grid*absorption, raman=photons*total,
                raman_diagonal=photons*diagonal, omitted=1.-float(probabilities.sum()))


def example(disorder='independent', tensor='norm', temperature=195.):
    """Two nonparallel dipoles and two surfaces with different normal modes."""
    angles = np.array([.28, -.19])
    c, s = np.cos(angles), np.sin(angles)
    return dict(frequency=np.array([700., 1040.]), e00=np.array([18300., 19120.]),
                displacement=np.array([[.78, -.59], [-.63, .91]]),
                excited_frequency=np.array([[720., 930.], [650., 1150.]]),
                gamma=np.array([230., 245.]), dipole=np.array([.73, .66]),
                sigma=np.array([105., 105. if disorder == 'shared' else 145.]),
                direction=np.array([[1., 0., 0.], [.6, .8, 0.]]),
                duschinsky=np.array([[c, -s], [s, c]]).transpose(2, 0, 1),
                grid=np.linspace(17120., 21200., 47), laser=np.linspace(17310., 21030., 41),
                temperature=temperature, tensor=tensor, disorder=disorder)


def align(data, change):
    indices = {tuple(v): i for i, v in enumerate(data['quanta_change'])}
    pick = [indices[tuple(v)] for v in change]
    return {key: data[key][:, pick] for key in ('raman', 'raman_diagonal')}


def inverse(disorder='independent', tensor='norm'):
    """Fit a two-state thermal scan against coordinate-integral data."""
    from electrolites import asa

    kw = example(disorder, tensor)
    coarse = reference(**kw, levels=16, tail=1.e-17)
    data = reference(**kw, levels=23, tail=1.e-20)
    options = dict(kw, order=2, branches='all', thermal_tol=1.e-10)
    forward = asa.profiles(**options)
    target = align(data, forward['quanta_change'])
    target['absorption'] = data['absorption']
    angles = np.arctan2(kw['duschinsky'][:, 1, 0], kw['duschinsky'][:, 0, 0])[:, None]
    options.pop('duschinsky')
    options.update(mode_angles=angles+np.array([[-.036], [.031]]),
                   e00=kw['e00']+[21., -25.], gamma=kw['gamma']*1.06, sigma=kw['sigma']*.94,
                   displacement=kw['displacement']*.95, dipole=kw['dipole']*.97,
                   excited_frequency=kw['excited_frequency']*1.01)
    ga = np.arange(len(kw['grid'])) % 3 == 1
    gr = np.arange(len(kw['laser'])) % 3 == 1
    fit = asa.fit_profiles(**options, absorption=target['absorption'], raman=target['raman'],
                           weights=~ga, raman_weights=~gr[:, None])
    errors = dict(disorder=disorder, tensor=tensor, temperature=kw['temperature'],
                  nfev=fit['nfev'], rank=fit['rank'], nvar=len(fit['variables']),
                  converged=fit['converged'], omitted=fit['omitted_population'],
                  states=len(fit['population']), profiles=len(fit['shift']),
                  withheld_absorption=int(ga.sum()), withheld_raman=int(gr.sum()))
    for key in ('absorption', 'raman', 'raman_diagonal'):
        peak = target[key].max()
        errors['truncation_'+key] = float(abs(coarse[key]-data[key]).max()/peak)
        errors[key] = float(abs(forward[key]-target[key]).max()/peak)
        withheld = ga if key == 'absorption' else gr
        delta = abs(fit[key]-target[key])[withheld]
        errors['fit_'+key] = float(delta.max()/peak)
        if key == 'raman':
            errors['fit_per_line'] = float((delta.max(axis=0)/target[key].max(axis=0)).max())
    for key in ('e00', 'dipole', 'displacement', 'gamma', 'sigma', 'excited_frequency', 'duschinsky'):
        errors[key+'_absolute'] = float(abs(kw[key]-fit[key]).max())
    errors['angle_absolute'] = float(abs(fit['mode_angles']-angles).max())
    return errors


def esd():
    """Compare the same projected surfaces in the existing 0 K RR and thermal ABS fixtures."""
    from benchmarks import rraman, vibronic
    from electrolites import asa

    for name, row in vibronic.cases().items():
        m = row['model']
        if 'duschinsky' not in m:
            continue
        spec = row['absorption']
        x = np.linspace(*spec['grid'])[spec['index']]
        opts = dict(frequency=m['mode_frequency'], displacement=m['displacement'], e00=m['e00'],
                    dipole=np.linalg.norm(m['transition_dipole']), grid=x,
                    excited_frequency=m['excited_frequency'], duschinsky=m['duschinsky'])
        r = asa.profiles(**opts, order=2, laser=m['laser'], sigma=m['sigma'], gamma=m['gamma'])
        rr = rraman.compare(m, dict(r, mode_frequency=r['frequency'], frequency=r['shift']))
        # Compare unnormalized ground and excited integration measures
        # against the unitary convention without fitting either scale.
        det = abs(float(np.linalg.det(m['duschinsky'])))
        def scale(factor):
            raw = dict(r, mode_frequency=r['frequency'], frequency=r['shift'],
                       activity=factor**2*r['activity'])
            return rraman.compare(m, raw)['scale']

        a = asa.profiles(**opts, temperature=row['temperature'], order=0,
                         gamma=row['gamma'], sigma=row['sigma'])
        y = np.array(spec['values'])
        ratio = spec['npoints']/spec['coarse_npoints']
        limit = y+(y-spec['coarse_values'])/(ratio-1)
        yield dict(case=name, temperature=row['temperature'], determinant=det,
                   absorption=float(abs(a['absorption']-y).max()/y.max()),
                   absorption_limit=float(abs(a['absorption']-limit).max()/limit.max()),
                   absorption_ground=float(abs(det*a['absorption']-limit).max()/limit.max()),
                   absorption_excited=float(abs(a['absorption']/det-limit).max()/limit.max()),
                   raman_shape=rr['shape'], raman_scale=rr['scale'], raman_excitation=rr['excitation'],
                   raman_ground=scale(det), raman_excited=scale(1./det))


if __name__ == '__main__':
    for case in esd():
        print(json.dumps(case, allow_nan=False), flush=True)
    for mode, convention in itertools.product(('shared', 'independent'), ('norm', 'isotropic')):
        print(json.dumps(inverse(mode, convention), allow_nan=False), flush=True)
