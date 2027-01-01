"""Reproduce the independent checks in docs/M3_NQR_SPECTRA.md."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import spherical_jn

from electrolites import aniso_hyperfine_epr as hf, efg_hfc, nmr, nqr


def _figure(path, digest, page, image=None):
    import pypdf
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('figure coordinates refer to the specified arXiv version only')
    resources = pypdf.PdfReader(str(path)).pages[page-1]['/Resources']
    return resources['/XObject'][f'/Im{image or page}'].get_data().decode('latin1')


def _xy(s):
    return np.array(re.findall(r'^([\d.]+) ([\d.]+) [ml]', s, flags=re.M), float)


def chlorate_data(path):
    """Teles et al., angular markers, four fitted branches, and equilibrium peaks."""
    digest = 'c96764d2a9cf49ef0c54794d8c0b0755e8933b1a227a757c926b249a40fd2658'
    form = _figure(path, digest, 4)

    def axes(x, y):
        return (x-242.465)*180/(323.868-242.465), (y-469.987)*16/(547.701-392.273)

    markers = []
    for item in form.split('q 0.4 w\n')[1:]:
        shape = item.split('\nQ', 1)[0]
        a = _xy(shape)
        if not a.size or max(a[:, 0]) > 364:
            continue
        if ' c' in shape:
            k = 1  # circle
            x, y = a[0]-[1.768, 0.]
        elif len(a) == 5:
            k = 0  # square
            x, y = a[:-1].mean(axis=0)
        elif len(a) == 4:
            k = 2 if abs(a[1, 1]-a[2, 1]) < .01 else 3  # triangles
            x, y = a[:-1].mean(axis=0)
        else:
            raise ValueError('unknown marker')
        markers.append([k, *axes(x, y)])
    curves = []
    for part in form.split('S\nQ'):
        pts = _xy(part)
        if 90 < len(pts) < 105:
            curves.append(np.array([[len(curves), *axes(x, y)] for x, y in pts]))
    if len(markers) != 82 or list(map(len, curves)) != [98, 100, 100, 100]:
        raise ValueError('unexpected angular plot')
    x, y = _xy(_figure(path, digest, 5)).T
    x = (x-281.7035)*30/(347.43-215.977)
    peaks = []
    for centre in (-5.25, -1.75, 1.75, 5.25):
        j = np.where((abs(x-centre) < 1.) & (y > 715.))[0]
        peaks.append(x[j[np.argmax(y[j])]])
    return np.array(markers), np.concatenate(curves), np.array(peaks)


def angular_fit(points):
    k, phi, y = points.T

    def residual(x):
        field, offset, projection = np.r_[x, np.array([.73, 0., 1.])[len(x):]]
        c = np.cos(np.deg2rad(phi+offset))*projection
        f = np.sqrt(4.-3*c*c)
        branches = np.choose(k.astype(int), [f-3*c, -f-3*c, f+3*c, 3*c-f])
        return .5*4.176*field*branches-y

    def report(x):
        print('B/mT, optional offset and projection', x, 'RMS/kHz', np.sqrt(np.mean(residual(x)**2)))

    report([.730])
    for initial in ([.86], [.86, 0., .95]):
        fit = least_squares(residual, initial)
        report(fit.x)


def chlorate(path):
    site = nqr.Nucleus.principal(1.5, 4.176, 56.2)
    c = 2/np.sqrt(39)
    axis = np.array([np.sqrt(1.-c*c), 0., c])
    for b in (.730, .884):
        spectrum = site.lines(.001*b*axis, temperature_k=293., polarization=[0., 1., 0.])
        delta = (spectrum.frequency_mhz[spectrum.frequency_mhz > 28.]-28.1)*1000
        print('KClO3 B/mT', b, 'offset/kHz', delta, 'spacing', np.diff(delta))
    if path:
        data, curves, peaks = chlorate_data(path)
        for name, points in [('markers', data), ('lines', curves)]:
            print('angular', name, len(points))
            angular_fit(points)
        print('equilibrium peak positions, spacing (kHz)', peaks, np.diff(peaks),
              'implied B/mT', np.diff(peaks).mean()/(3*c*4.176))


def nitrite_data(path):
    """Silani et al., Fig. 4(c), signed RF response from vertical error bar centres."""
    digest = 'bae8a9943ea1ec0efbaf68793ef04a3abfcfff9f7c2979afcb920781443f6e06'
    form = _figure(path, digest, 5, image=4)
    for name, color, step in [('coil', '0.931 0.133 0.142', 10.), ('NV', '0.227 0.327 0.645', 500.)]:
        part = form.split(color+'  SCN\n0.5 w 3.239 M 2 J \nq 1 0 0 1 328.', 1)[1]
        chunk = part.split('0.281 w 3.25 M', 1)[1].split('0.281 w', 1)[0]
        pattern = r'q 1 0 0 1 ([\d.]+) ([\d.]+) cm\n0 0 m\n0 -([\d.]+) l'
        bars = np.array(re.findall(pattern, chunk), float)[:7]
        x, y, height = bars.T
        volts = (x-322.7959)*.3/107.469
        if not np.allclose(volts, [.015, .030, .060, .120, .150, .200, .240], atol=1.e-5):
            raise ValueError('unexpected voltage axis')
        scale = step/(167.8646-152.7766)
        yield name, volts, (y-height/2-152.7766)*scale, height*scale/2


def nitrite(path):
    gamma, eta, freq = 3.077, .38, 3.608
    site = nqr.Nucleus.principal(1., gamma, 4*freq/(3-eta), eta)
    alpha = minimize_scalar(lambda a: -spherical_jn(1, a), bounds=(0., np.pi),
                            method='bounded', options={'xatol': 1.e-10}).x
    pulse = site.nutation(freq, alpha/(2*np.pi*gamma*300.), 300.,
                          temperature_k=293., powder_order=20)
    print('NaNO2 peak angle/deg', np.rad2deg(alpha), 'spin', pulse.amplitude_mhz_t.imag/gamma,
          'M/uA per m', pulse.magnetization(1.89e28).imag*1.e6)
    if not path:
        return
    for name, v, y, error in nitrite_data(path):
        print('detector', name, 'voltage V, amplitude, error', np.c_[v, y, error])

        def residual(k, report=False):
            t = 300.
            p = site.nutation(freq, v*k*.001, t, temperature_k=293., powder_order=14)
            response = p.amplitude_mhz_t.imag
            scale = response @ y/(response @ response)
            delta = scale*response-y
            if report:
                print(name, 'K mT/V', k, 'peak', scale*pulse.amplitude_mhz_t.imag[0],
                      'RMSE', np.sqrt(np.mean(delta**2)), 'predicted', scale*response)
            return delta

        residual(5.01, True)
        fit = least_squares(residual, [5.01], bounds=(3., 7.))
        residual(fit.x[0], True)


def chlorine_isotopes():
    # Dalgleish, Glasgow PhD thesis, Table 2.3, 293 K point pairs in MHz.
    observed = np.array([[24.704, 19.522], [25.164, 19.870], [26.644, 21.018], [27.229, 21.480]])
    predicted = []
    for reference in observed[:, 0]:
        site = nqr.Nucleus.principal(1.5, 3.476, 2*reference*.06435/.08165)
        predicted.append(site.powder(temperature_k=293.).frequency_mhz[0])
    print('35Cl, 37Cl, prediction, error (MHz)', np.c_[observed, predicted, predicted-observed[:, 1]])


def native(root, name, reference, electronic_cq, sigma):
    """Read the three controlled ORCA 7 examples, comparing only common electronic inputs."""
    folder = root/name
    text = (folder/'calc.out').read_text()
    if (int((folder/'calc.status').read_text()) != 0 or 'ORCA TERMINATED NORMALLY' not in text
            or 'Program Version 7.' not in text):
        raise ValueError('expected a completed ORCA 7 run')
    qtext = text.split('Quadrupole tensor eigenvalues', 1)[1]
    cq = float(re.search(r'e\*\*2qQ\s+=\s*(\S+)', qtext).group(1))
    eta = float(re.search(r'eta\s+=\s*(\S+)', qtext).group(1))
    section = text.split('Total shielding tensor (ppm):', 1)[1].strip().splitlines()
    shielding = np.array([line.split() for line in section[:3]], float)
    # The specified structures align with their principal axes.
    site = nqr.Nucleus.principal(reference.spin, reference.gamma_mhz_t, cq, eta)
    delta = site.powder(temperature_k=293.).frequency_mhz-reference.powder(temperature_k=293.).frequency_mhz
    print(name, 'ORCA C_Q, eta, max |delta sigma| ppm, delta C_Q Hz, delta NQR Hz',
          cq, eta, abs(sigma-shielding).max(), (cq-electronic_cq)*1.e6, delta*1.e6)


def molecular(outputs):
    cases = [('HCl', 'Cl 0 0 0; H 0 0 1.27455', 0, [-.08165, -.06435]),
             ('NO2-', 'N 0 0 0; O 1.065 0 .586; O -1.065 0 .586', -1, [.02044])]
    for name, geometry, charge, moments in cases:
        mol = gto.M(atom=geometry, basis='def2-tzvp', charge=charge, verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1.e-13)
        sigma = nmr.shielding(mf, atoms=[0])['total'][0]
        record = efg_hfc.efg(mf, atoms=[0])[0]
        for q in moments:
            gamma = {-.08165: .5479162, -.06435: .4560824, .02044: .403761}[q]*nqr.MU_N_MHZ_T
            site = nqr.Nucleus(record['I'], gamma,
                               hf.quadrupole_from_efg(record['I'], record['V'], q),
                               shielding_ppm=sigma)
            print(name, 'energy, Q, C_Q, eta, shielding, NQR/MHz', mf.e_tot, q,
                  record['principal'][2]*q*efg_hfc.AU_BARN_TO_MHZ, record['eta'],
                  np.trace(sigma)/3., site.powder(temperature_k=293.).frequency_mhz)
            if outputs:
                key = {-.08165: 'hcl35', -.06435: 'hcl37', .02044: 'nitrite'}[q]
                native(outputs, key, site, record['principal'][2]*q*efg_hfc.AU_BARN_TO_MHZ, sigma)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chlorate', type=Path, help='Teles et al. arXiv PDF')
    parser.add_argument('--nitrite', type=Path, help='Silani et al. arXiv PDF')
    parser.add_argument('--native', type=Path, help='root containing the three completed ORCA runs')
    args = parser.parse_args()
    chlorate(args.chlorate)
    nitrite(args.nitrite)
    chlorine_isotopes()
    molecular(args.native)


if __name__ == '__main__':
    main()
