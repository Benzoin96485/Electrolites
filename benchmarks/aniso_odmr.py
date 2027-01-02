"""Independent checks for optically detected magnetic resonance."""
import argparse
from pathlib import Path

import numpy as np

from electrolites import aniso_hyperfine_epr as hf
from electrolites.aniso_endor import MUB_MHZ_T
from electrolites.aniso_nuclear_bath import MU_N_MHZ_T
from electrolites.aniso_odmr import ODMR, Rates, Triplet

X, Y, Z = np.eye(3)
RATES = Rates(63.7, 9.3, 53., .9, .5)


def triplet(d=2870., strain=0., *, nuclei=()):
    return Triplet(np.array([strain, -strain, d])/hf.MHZ_PER_CM,
                   g=28025./MUB_MHZ_T, nuclei=nuclei)


def nv(field, *, hyperfine=False, strain=0., d=2870., dephasing=0., rates=RATES):
    ground, excited = (), ()
    if hyperfine:
        g = 3.077/MU_N_MHZ_T
        q = [0., 0., -4.96]
        ground = (hf.Nucleus(1., g, [-2.70, -2.70, -2.14], q),)
        excited = (hf.Nucleus(1., g, 0., q),)
    return ODMR(triplet(d, strain, nuclei=ground), triplet(1420., nuclei=excited),
                rates, field, dephasing_per_us=dephasing,
                nuclear_reset_per_us=.05 if hyperfine else 0.)


def _calibrate(x, y):
    """Training rows only. Two Lorentzian components with shared width."""
    from scipy.optimize import least_squares

    u = x-2870.

    def residual(p):
        base, slope, center, e, w, a, b = p
        v = u-center
        return base+slope*u-y-a/(1+((v+e)/w)**2)-b/(1+((v-e)/w)**2)

    depth = np.ptp(y)*.6
    candidates = []
    for offset, split in [(0., 2.), (2., 3.5), (-1., 5.), (0., 8.)]:
        fit = least_squares(residual, [1., 0., offset, split, 2., depth, depth],
                            bounds=([.6, -.02, -10., 0., .2, 0., 0.],
                                    [1.4, .02, 10., 12., 10., 1., 1.]), max_nfev=400)
        candidates.append(fit)
    fit = min(candidates, key=lambda p: p.cost)
    if not fit.success:
        raise ArithmeticError(fit.message)
    return fit.x


def _predict(x, y):
    # The +E and -E states couple to the x and y components of the drive.
    _, _, offset, e, w, a, b = _calibrate(x[::2], y[::2])
    pump = .8
    model = nv(0.*Z, d=2870.+offset, strain=e, dephasing=2*np.pi*w-pump)
    sig = model.sweep(x, 7.e-7, np.sqrt(b)*X+np.sqrt(a)*Y, pump_per_us=pump)
    base = np.stack([np.ones(len(x)), x-2870.], axis=1)

    def rmse(matrix):
        coeff = np.linalg.lstsq(matrix[::2], y[::2], rcond=None)[0]
        return np.mean((matrix[1::2] @ coeff-y[1::2])**2)**.5

    return (len(y[1::2]), offset+2870., 2*e, w, a, b,
            rmse(base), rmse(np.column_stack([base, sig.contrast])))


def spectra(data_zip, save=None):
    """Oshnik et al. Zenodo 14697917. Keep every fine scan, including repeats."""
    from zipfile import ZipFile
    import csv

    rows = {}
    with ZipFile(data_zip) as z:
        for name in z.namelist():
            if not (name.startswith('Data/ODMR/') and name.endswith('.txt')):
                continue
            with z.open(name) as fp:
                x, y = np.loadtxt(fp, delimiter=',', skiprows=1).T
            x *= 1000
            if np.max(np.abs(np.diff(x))) > .5001:
                print('coarse', name)
                continue
            rows[name] = _predict(x, y)
    if save:
        with Path(save).open('w', newline='') as fp:
            writer = csv.writer(fp)
            writer.writerow(['file', 'n_test', 'D', '2E', 'HWHM', 'left_depth', 'right_depth',
                             'rmse_affine', 'rmse_odmr'])
            for name, fields in rows.items():
                writer.writerow([name, *fields])
    groups = sorted({name.split('/')[2] for name in rows})
    for group in groups+['all']:
        data = np.array([row for name, row in rows.items()
                         if group == 'all' or name.split('/')[2] == group])
        n = data[:, 0]
        rms = np.sqrt(np.average(data[:, -2:]**2, axis=0, weights=n))
        print(group, len(n), int(sum(n)), 'mean D,2E', data[:, 1:3].mean(0),
              'med', np.median(data[:, 1:3], 0), 'RMSE', rms,
              'improved', sum(data[:, -2] > data[:, -1]))


def markers(pdf):
    """Tetienne et al., arXiv 1206.1201, Fig. 3(c). Extract data symbols."""
    import re
    from pypdf import PdfReader

    page = PdfReader(pdf).pages[7]
    raw = page['/Resources']['/XObject']['/Im3'].get_data()
    tokens = ' '.join(raw.decode('latin1').split())
    records = {0: [], 15: [], 72: []}
    for path in re.findall(r'4\.227516 236\.5 cm (.*?) S Q', tokens):
        parts = path.split()
        x, y = map(float, parts[:2])
        if parts[-1] == 're':
            records[15].append([x+1.5, y+1.5])
        elif 'c' in parts:
            records[72].append([x+1.5, y])
        elif parts.count('l') == 2:
            records[0].append([x, (y+2*float(parts[4]))/3])
    if [len(v) for v in records.values()] != [149, 146, 142]:
        raise ValueError('unexpected symbols in Fig. 3(c)')
    # Linear calibrations from the labeled x ticks and log-count decades.
    tx = np.polyfit([59.5, 106.5, 152.5, 199.5], [0., 20., 40., 60.], 1)
    ty = np.polyfit([193.5, 137.5, 82.5, 26.5], [1., 2., 3., 4.], 1)
    for b, points in records.items():
        x, y = np.asarray(points).T
        yield b, np.polyval(tx, x)*.001, 10**np.polyval(ty, y)


def transients(pdf, probability=.5):
    """Illustrative pump probability. Calibrate one count scale at B=0."""
    theta = np.deg2rad(55.)
    curves = list(markers(pdf))

    def readout(b, t, p):
        field = b*.001*(np.sin(theta)*X+np.cos(theta)*Z)
        model = nv(field)
        return model.pulsed(t, period_us=.1, excitation_probability=p)

    if probability is None:
        # One common count scale and one excitation probability from 0 and 15 mT.
        from scipy.optimize import brentq

        def mismatch(p):
            factors = []
            for b, t, counts in curves[:2]:
                take = t <= .04
                sim = readout(b, t[take], p)
                factors.append(counts[take].sum()/sim.emission_per_us.sum())
            return factors[0]-factors[1]

        probability = brentq(mismatch, .01, 1.)
    for b, t, counts in curves:
        transient = readout(b, t, probability)
        light = transient.emission_per_us
        take = t <= .04
        if b == 0:
            scale = counts[take].sum()/light[take].sum()
        residual = scale*light-counts
        r = np.sqrt(np.mean(residual**2))/counts.max()
        print('pump', probability, 'mT', b, 'count scale', scale, 'symbols', len(t),
              'peak-norm RMS', r, '0-40 ns count ratio', scale*light[take].sum()/counts[take].sum(),
              'photons', transient.photons_per_cycle)


def resonances(ground, field_t):
    """Positions with appreciable strength in the static electron-only probe."""
    from electrolites.aniso_cw_epr import lines

    s = hf.from_tensors(1., ground.nuclei, d_cm=ground.d_cm, g=ground.g)
    catalog = lines(s.model, field_t, 300., orientation=Z, drive=s.electron)
    return np.sort(catalog.frequency_ghz[catalog.strength_mu_b2 > .5]*1000)


def _six_lines(ground, backend, *, centers=None):
    field = .005
    expected = resonances(ground, field)
    # Three strong resolved transitions in each triplet branch.
    excited = triplet(1420., nuclei=(hf.Nucleus(1., .403761, 0.),))
    m = ODMR(ground, excited, RATES, field*Z, dephasing_per_us=1.,
             nuclear_reset_per_us=.05)
    if centers is None:
        centers = expected
    frequencies = (centers[:, None]+np.arange(-12, 13)*.01).ravel()
    light = m.sweep(frequencies, 3.e-6, X, pump_per_us=.8, backend=backend)
    curves = light.contrast.reshape(len(expected), -1)
    print('lines', expected, 'grid offset kHz', (curves.argmax(1)-12)*10,
          'peak contrast', curves.max(1))
    return expected, light.contrast


def nh_tensors():
    """Archived ORCA 7 response and freshly computed ground-triplet NH tensors."""
    import json
    from pyscf import gto, scf
    from benchmarks.aniso_hyperfine_epr import DATA
    from electrolites import efg_hfc, epr_response as epr

    row = json.loads(DATA.read_text())['nh']

    def build(g, d, a, v):
        q = hf.quadrupole_from_efg(1., v, .02044)
        return Triplet(d, g, (hf.Nucleus(1., .403761, a, q),))

    ref = build(row['g'], row['d'], row['A'][0], row['efg'][0]['V'])
    mol = gto.M(atom='N 0 0 0; H 0 0 1.95', unit='bohr', spin=2, basis='def2-svp', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    g = epr.g_tensor(mf, origin=(0., 0., 0.)).g
    d = epr.zfs(mf, spin_spin='direct').tensor_cm
    factors = {0: .403761, 1: 5.58569468}
    first = np.array([i['A'] for i in efg_hfc.hfc(mf, g_factors=factors)])
    a = (first+epr.hyperfine_soc(mf, g_factors=factors).A
         + epr.hyperfine_gauge(mf, g_factors=factors).A)
    ours = build(g, d, a[0], efg_hfc.efg(mf)[0]['V'])
    return ref, ours


def nh(backend):
    """Compare two ground-state tensor sets using identical trial optical parameters."""
    ref, ours = nh_tensors()
    print('NH g,D,A and Q', ours)
    f0, c0 = _six_lines(ref, backend)
    f, c = _six_lines(ours, backend)
    print('NH max MHz, centered contrast delta', max(abs(f-f0)), max(abs(c-c0)))
    _, actual = _six_lines(ours, backend, centers=f0)
    print('NH maximum contrast delta on common grid', max(abs(actual-c0)))
    return f, c


def profile(backend):
    m = nv(.001*Z, hyperfine=True, dephasing=.5)
    f = 2841.975+np.arange(-300, 301)*.01
    curves = []
    for order in [1, 2, 3]:
        out = m.sweep(f, 4.e-6, X, pump_per_us=1., order=order, backend=backend)
        from scipy.signal import find_peaks
        peaks = find_peaks(out.contrast, prominence=.001)[0]
        print('14N order', order, 'peaks', f[peaks], 'contrast', out.contrast[peaks],
              'omitted rate', max(out.omitted_drive_per_us))
        if curves:
            print('max contrast change', max(abs(curves[-1]-out.contrast)))
        curves.append(out.contrast)
    return np.asarray(curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--nh', action='store_true')
    parser.add_argument('--pdf', type=Path)
    parser.add_argument('--zip', type=Path)
    parser.add_argument('--save-scans', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    outputs = {'contrast': profile(args.backend)}
    if args.nh:
        outputs['nh_mhz'], outputs['nh_contrast'] = nh(args.backend)
    if args.output:
        np.savez(args.output, **outputs)
    if args.pdf:
        for probability in [.1, .5, 1., None]:
            transients(args.pdf, probability)
    if args.zip:
        spectra(args.zip, args.save_scans)


if __name__ == '__main__':
    main()
