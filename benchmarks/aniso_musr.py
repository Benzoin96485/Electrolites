"""Muonium contact and CaF2 polarization. See docs/M3_ANISO_MUSR.md."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf
from pyscf.data.nucprop import ISOTOPE_GYRO

from electrolites import aniso_musr as mu, aniso_nuclear_bath as nb, efg_hfc

LATTICE = 5.451
FLUORINE = ISOTOPE_GYRO[9][0][2]*nb.MU_N_MHZ_T


def moment_scale(radius, shift=0.):
    """Match the second moment beyond two nearest neighbours on the F lattice.

    Radius is in units of the F-F spacing. Shift displaces the eight
    next-nearest F sites inward in angstrom in the target crystal.
    """
    spacing = LATTICE/2
    x = np.arange(-radius, radius+1, dtype=float)
    plane = x[:, None]**2+x**2
    distant = 0.
    for z in np.arange(radius)+.5:
        r2 = plane+z*z
        distant += 2*np.sum(r2[(r2 > 1.25) & (r2 <= radius**2)]**-3)
    distant += 4*np.pi/(3*radius**3)
    shell = 8/1.25**3
    target = distant+8/(np.sqrt(1.25)-shift/spacing)**6
    return (shell/target)**(1/6)


def fluorite(distance=1.172, scale=.920, *, mode='geometry', gamma=FLUORINE):
    """Two nearest fluorines and an optional second shell from the cubic lattice."""
    sites = [[0., 0., 0.], [0., 0., distance], [0., 0., -distance]]
    if scale is not None:
        for sign in (-1, 1):
            for z in (-1, 1):
                for x, y in ((sign, 0), (0, sign)):
                    sites.append(LATTICE/2*np.array([x, y, z*.5]))
    positions = np.array(sites)
    if mode == 'geometry' and scale is not None:
        positions[3:] *= scale
    bath = [mu.Site(.5, gamma)]*(len(sites)-1)
    if mode == 'geometry':
        return mu.Cluster.dipolar(bath, positions)
    if mode not in ('coupling', 'star'):
        raise ValueError(mode)
    moments = np.r_[mu.GAMMA_MU_MHZ_T, np.full(len(bath), gamma)]
    pairs = nb.dipolar_pairs(moments/nb.MU_N_MHZ_T, positions)
    return mu.Cluster(bath, [(i, j, a/scale**3 if i == 0 and j > 2 else a)
                             for i, j, a in pairs if mode != 'star' or i == 0])


def plots(path):
    """Figure 3a markers, unclipped symmetric error bars and separate theory lines."""
    import pypdf
    digest = '5b742ce129a2333250fa789a18368ddbcadf6eaab35d7bd17f3ab83bdc5d1867'
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('calibrated for the documented arXiv PDF only')
    pdf = pypdf.PdfReader(str(path))
    form = pdf.pages[13]['/Resources']['/XObject']['/Im3'].get_data().decode('latin1')

    def time(x):
        return (x-360.156)*20/(2911.34-360.156)

    def asymmetry(y):
        return (y-2240.4)/158.74

    pattern = r'^([\d.]+) ([\d.]+) m\n\1 ([\d.]+) l\nS'
    a = np.array(re.findall(pattern, form, flags=re.M), float)
    a = a[(a[:, 0] > 363) & (a[:, 0] < 2912) & (a[:, 1] > 2240.41) & (a[:, 1] < 3827.79)]
    u, d = a[a[:, 2] > a[:, 1]], a[a[:, 2] < a[:, 1]]
    ok = (u[:, 2] < 3827.79) & (d[:, 2] > 2240.41)
    if len(u) != 171 or not np.array_equal(u[:, :2], d[:, :2]) or ok.sum() != 152:
        raise ValueError('unexpected error bars')
    data = time(u[ok, 0]), asymmetry(u[ok, 1]), .5*(u[ok, 2]-d[ok, 2])/158.74
    full = time(u[:, 0]), asymmetry(u[:, 1]), (u[:, 2]-u[:, 1])/158.74
    curves = []
    for color in ('0 0 1 RG', '0.501953 G'):
        line = form.split(color+'\n', 1)[1].split('\nS\n', 1)[0]
        x, y = np.array(re.findall(r'^([\d.]+) ([\d.]+) [ml]', line, flags=re.M), float).T
        # A duplicate endpoint is drawn at the right border.
        t = np.arange(201)*.1
        if not np.allclose(time(x[:201]), t, atol=.0001):
            raise ValueError('unexpected theoretical time grid')
        curves.append((t, asymmetry(y[:201])))
    return data, *curves, full


def compare(p, y, error):
    design = np.column_stack((p, np.ones_like(p)))
    coefficients = np.linalg.lstsq(design/error[:, None], y/error, rcond=None)[0]
    residual = design @ coefficients-y
    return (*coefficients, np.sqrt(np.mean(residual**2)), np.sum((residual/error)**2)/(len(y)-2))


def experiment(path, backend):
    data, solid, dashed, full = plots(path)
    t, y, sigma = data
    print('using upper bars only for sensitivity check, count', len(full[0]))
    print('CaF2 experiment points, range', len(t), t[0], t[-1], 'gamma_F', FLUORINE)
    predicted = moment_scale(80)
    for radius in (20, 40, 80):
        print('radius, ideal and displaced shell lambda', radius, moment_scale(radius),
              moment_scale(radius, .03))
    print('r, lambda, model, gamma_F, second moment, A0, Abg, RMSE, reduced chi2, '
          'early reduced chi2, curve A0, Abg, RMSE')
    grid = [(1.172, None, 'geometry'), (1.172, None, 'star'),
            (1.172, 1., 'geometry'), (1.172, predicted, 'geometry'),
            (1.172, .937, 'geometry'), (1.172, .920, 'geometry'),
            (1.172, .920, 'coupling'), (1.172, .920, 'star'),
            (LATTICE/4, predicted, 'geometry'), (1.134, .937, 'geometry')]
    for r, scale, mode in grid:
        model = fluorite(r, scale, mode=mode)
        t_ref, ref = dashed if scale is None else solid
        signal = model.polarization(np.r_[t, t_ref], powder=True, backend=backend)
        p, curve = signal[:len(t)], signal[len(t):]
        early = t <= 10.
        print(r, scale, mode, FLUORINE, model.second_moment_per_us2,
              *compare(p, y, sigma), compare(p[early], y[early], sigma[early])[-1],
              *compare(curve, ref, np.ones_like(ref))[:3])


def refit(path, backend):
    """Variable projection of amplitude and offset at each trial geometry."""
    from scipy.optimize import least_squares
    data, solid, dashed, full = plots(path)
    controls = [('experiment', data, 'geometry'), ('upper bars', full, 'geometry'),
                ('dashed', dashed, 'geometry'),
                ('solid', solid, 'geometry'), ('solid', solid, 'coupling')]
    for name, points, mode in controls:
        t, y = points[:2]
        error = points[2] if len(points) == 3 else np.ones_like(y)

        def residual(x, report=False):
            model = fluorite(x[0], x[1] if len(x) > 1 else None, mode=mode)
            p = model.polarization(t, powder=True, backend=backend)
            a, b, rms, _ = compare(p, y, error)
            f = (a*p+b-y)/error
            if report:
                print(name, mode, 'r and optional lambda', x, 'A0, Abg, RMSE', a, b, rms)
                if name in ('experiment', 'upper bars'):
                    print('reduced chi2', f @ f/(len(y)-2-len(x)))
            return f

        x0 = [1.172] if name == 'dashed' else [1.172, .920]
        fit = least_squares(residual, x0, diff_step=1.e-6, xtol=1.e-7, bounds=(.7, 1.5))
        if not fit.success:
            raise RuntimeError(fit.message)
        residual(fit.x, report=True)


# Lancaster et al., arXiv:0707.2761, Figs. 1, 2, 3 and Table I.
# Digits on the axes give x0, x/us, y0, y per percentage point, marker count.
_MAGNETS = [(1000.54, 171.83, 4851.96-10*71.595625, 71.595625, 206),
            (3635.53, (5241.12-3635.53)/12, 4994.68, 46.384, 402),
            (1000.54, 171.83, 5182.52-5*47.7305, 47.7305, 310)]
# Bond lengths in angstrom, angle in degrees, population, rates in 1/us.
_INPUTS = [(1.10, None, None, .43, .36, .56),
           (1.06, 1.56, 143., .65, .24, .45),
           (1.11, 1.61, 57., .73, .24, .43)]


def magnetic_data(path):
    import pypdf
    digest = '54ab19cd1df11edadaf9687d3b289874388217256ed8b003f6965b0cb2bc396f'
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('calibrated for the documented arXiv PDF only')
    document = pypdf.PdfReader(str(path))
    for page, spec in enumerate(_MAGNETS, 1):
        x0, dx, y0, dy, count = spec
        raw = document.pages[page].get_contents().get_data().decode('latin1')
        red, data = raw.split('1 0 0 RG\n', 1)[1].split('0 0 0 RG\n', 1)
        pattern = r'^([\d.]+) ([\d.]+) m\n\1 ([\d.]+) l\nS\n'
        bars = np.array(re.findall(pattern, data.split(' w\n', 1)[0], flags=re.M), float)
        if len(bars) != 2*count or not np.array_equal(bars[::2, :2], bars[1::2, :2]):
            raise ValueError('unexpected marker positions')
        t, y, sigma = ((bars[::2, 0]-x0)/dx, (bars[::2, 1]-y0)/dy,
                       (bars[::2, 2]-bars[1::2, 2])/(2*dy))
        if np.any(sigma <= 0.) or np.any(np.diff(t) <= 0.):
            raise ValueError('unexpected data order')
        x, z = np.array(re.findall(r'^([\d.]+) ([\d.]+) [ml]', red, flags=re.M), float).T
        yield (t, y, sigma), ((x-x0)/dx, (z-y0)/dy)


def magnet_cluster(case, *, linear=False, omit_bath_pair=False):
    r, d, angle, *_ = _INPUTS[case]
    gamma = [FLUORINE]
    xyz = [[0., 0., 0.], [r, 0., 0.]]
    if linear:
        gamma.append(FLUORINE)
        xyz.append([-r, 0., 0.])
    elif d is not None:
        proton = ISOTOPE_GYRO[1][0][2]*nb.MU_N_MHZ_T
        gamma.append(FLUORINE if case == 1 else proton)
        theta = np.deg2rad(angle)
        xyz.append([d*np.cos(theta), d*np.sin(theta), 0.])
    sites = [mu.Site(.5, g) for g in gamma]
    pairs = nb.dipolar_pairs(np.r_[mu.GAMMA_MU_MHZ_T, gamma]/nb.MU_N_MHZ_T, xyz)
    if omit_bath_pair:
        pairs = [p for p in pairs if p[0] == 0]
    return mu.Cluster(sites, pairs)


def magnets(path):
    for case, ((t, y, sigma), (tr, yr)) in enumerate(magnetic_data(path)):
        print('magnet', case+1, 'n, delay range, line vertices', len(t), t[0], t[-1], len(tr))
        print('model, A0, Abg, experimental RMSE, reduced chi2, plotted line RMSE')
        p, decay, width = _INPUTS[case][-3:]
        for label, options in [('reported', {}), ('linear', {'linear': True}),
                               ('central only', {'omit_bath_pair': True})]:
            model = magnet_cluster(case, **options)
            times = np.r_[t, tr]
            signal = model.polarization(times, powder=True)
            mixed = p*signal*np.exp(-decay*times)+(1-p)*np.exp(-(width*times)**2)
            print(label, *compare(mixed[:len(t)], y, sigma),
                  compare(mixed[len(t):], yr, np.ones_like(yr))[2])


def magnet_refit(path):
    """Compare equally flexible length scales, damping and signal fractions.

    The asymmetric geometries retain their two length ratios and angles.
    A separate nuisance-background sensitivity test treats case 1.
    """
    from scipy.optimize import least_squares
    for case, (experiment, curve) in enumerate(magnetic_data(path)):
        r, _, _, _, decay, width = _INPUTS[case]
        for name, target in [('data', experiment), ('red', curve)]:
            t, y = target[:2]
            sigma = target[2] if name == 'data' else np.ones_like(t)
            models = ['published']
            if name == 'data':
                models.append('linear')
            if case == 0:
                models.extend(['slope', 'exp-background'])
            for label in models:
                modes = magnet_cluster(case, linear=label == 'linear').spectrum(powder=True)

                def residual(x, report=False):
                    # All dipolar frequencies scale as 1/r^3.
                    z = modes.evaluate(t*(r/x[0])**3)
                    terms = [z*np.exp(-x[1]*t), np.exp(-(x[2]*t)**2), np.ones_like(t)]
                    if label == 'slope':
                        terms.append(t)
                    elif label == 'exp-background':
                        terms[2] = np.exp(-x[3]*t)
                    a = np.column_stack(terms)
                    c = np.linalg.lstsq(a/sigma[:, None], y/sigma, rcond=None)[0]
                    delta = a @ c-y
                    f = delta/sigma
                    if report:
                        print(case+1, name, label, 'r, lambda, sigma, optional bg rate', x,
                              'fraction, coefficients', c[0]/sum(c[:2]), c,
                              'RMSE', np.sqrt(np.mean(delta**2)))
                        if name == 'data':
                            print('reduced chi2', f @ f/(len(t)-len(c)-len(x)))
                    return f

                extra = [.008] if label == 'exp-background' else []
                lower, upper = [.8, 0., .02], [1.65, 3., 3.]
                if extra:
                    lower.append(0.)
                    upper.append(.1)
                fits = (least_squares(residual, [a, decay, width, *extra], bounds=(lower, upper))
                        for a in np.linspace(.95, 1.4, 6))
                best = min((f for f in fits if f.success), key=lambda f: f.cost)
                residual(best.x, report=True)


def muonium():
    gamma = mu.GAMMA_MU_MHZ_T/nb.MU_N_MHZ_T
    recoil = (1+1/206.768283)**-3
    for end in (16, 22, 28, 32):
        basis = [[0, [2.1**k, 1.]] for k in range(-5, end)]
        mol = gto.M(atom='H 0 0 0', spin=1, basis={'H': basis}, verbose=0)
        mf = scf.UHF(mol).run()
        a = efg_hfc.hfc(mf, g_factors={0: gamma})[0]['A']
        print('Gaussians, energy, fixed contact, reduced mass', len(basis),
              mf.e_tot, np.trace(a)/3., recoil*np.trace(a)/3.)
    model = mu.Cluster.muonium(a*recoil)
    for b in (0., .1, 1.):
        print('B/T, polarization at 0,50,100,150,200 ps', b,
              model.polarization(np.arange(5)*.00005, [0., 0., b]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fluorite', type=Path, help='Wilkinson and Blundell author manuscript')
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--magnets', type=Path, help='Lancaster et al. author manuscript')
    parser.add_argument('--refit', action='store_true', help='refit geometries to data and curves')
    args = parser.parse_args()
    if args.magnets:
        magnets(args.magnets)
        if args.refit:
            magnet_refit(args.magnets)
    if args.fluorite:
        experiment(args.fluorite, args.backend)
        if args.refit:
            refit(args.fluorite, args.backend)
    muonium()


if __name__ == '__main__':
    main()
