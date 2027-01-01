"""All-optical 15N FID versus Bürgler et al., Zenodo 7802020."""
import argparse
import io
from pathlib import Path
import zipfile

import numpy as np
from scipy.io import loadmat
from scipy.linalg import expm
from scipy.optimize import least_squares

from benchmarks.aniso_optical_polarization import (
    MU_N_MHZ_T, Rates, _triplet, field, nitrogen15, rms,
)
from electrolites.aniso_optical_fid import OpticalFID, _delayed
from electrolites.aniso_optical_polarization import Polarizer


PARAMETERS = np.array([
    [66., 0., 57., 1., .7],
    [77., 0., 30., 3.3, 0.],
    [62.7, 12.97, 80., 3.45, 1.08],
    [63.2, 10.8, 60.7, .8, .4],
    [67.4, 9.9, 96.6, 4.83, 1.055],
])
S, GI, D, A = 2.802494716, .000431744, 2870.760402, 3.65
GRID = np.linspace(0., 50., 101)
PUMP = .3541*62.7


def data(folder, group, stem):
    with zipfile.ZipFile(folder/(group+'.zip')) as archive:
        return loadmat(io.BytesIO(archive.read(group+'/'+stem+'.mat')), simplify_cells=True)


def van_vleck(bx, bz):
    """Paper Eq. (5) in kHz, given B components in gauss."""
    f = S/(D**2-(S*bz)**2)
    return 1.e3*np.hypot((GI-2*A*D*f)*bx, (GI+A**2*f)*bz)


def exact(bx, bz):
    """Independent 6x6 eigenvalue check below the ground-state crossing."""
    i = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], np.diag([1., -1.])])/2.
    v = np.diag([1., 1.], 1)/np.sqrt(2.)
    s = np.array([v+v.T, -1j*(v-v.T), np.diag([1., 0., -1.])])
    h0 = np.kron(np.eye(2), D*s[2]**2)
    h0 = h0+sum(a*np.kron(x, y) for x, y, a in zip(i, s, (A, A, 3.03), strict=True))
    h = h0+sum(np.asarray(b)[..., None, None]*(S*np.kron(np.eye(2), s[j])
               + GI*np.kron(i[j], np.eye(3))) for j, b in [(0, bx), (2, bz)])
    e, u = np.linalg.eigh(h)
    if np.min(np.sum(abs(u[..., [1, 4], :2])**2, axis=-2)) < .9:
        raise ValueError('low-lying pair no longer dominated by electron m=0')
    return 1.e3*(e[..., 1]-e[..., 0])


def archived_spectrum(photons, t=GRID, padding=11, band=(150., 350.)):
    """Match the archived linear detrending and 11-fold extended axis."""
    n = len(t)
    basis = np.array([np.ones(n), t-t.mean()]).T
    clean = photons-(photons @ basis) @ np.linalg.pinv(basis)
    amp = abs(np.fft.rfft(clean, n=n*padding))/n
    freq = np.arange(amp.shape[1])*1.e3/(t[-1]*padding)
    peak = np.argmax(np.where((freq > band[0]) & (freq < band[1]), amp, -1.), axis=1)
    avg = (2.*amp.sum(axis=1)-amp[:, 0])/(n*padding)
    height = amp[np.arange(len(peak)), peak]-avg
    return np.array([freq[peak], 4*height/photons.mean(axis=1), height])


def historical(fields, *, projected=True, rate_factor=2*np.pi, samples=24, pump=PUMP):
    """Diagnostic of supplementary Eqs. 15-17 and archived readout.

    Projection-only crossing loss need not preserve positivity. This
    reconstruction never supplies a physical state to the production API.
    """
    rates = PARAMETERS[3]*rate_factor
    m = nitrogen15(rates=Rates(*rates))
    e = m._model._blocks[1]
    if projected:
        # Undo the anticommutator decay on off-diagonal electron blocks.
        index = np.arange(6)//2
        rate = np.where(index == 1, rates[1], rates[2])
        off = (index[:, None] != index[None, :])
        m._operators[0, e, e] += np.diag((off*(rate[:, None]+rate[None, :])*.5).ravel())
    row = m._model._trace.astype(complex)
    row[:e.start] = row[e.stop:] = 0.
    y = []
    for b in fields:
        on = m._matrix(b, pump*rate_factor)
        dark = m._matrix(b, 0.)
        x = expm(.29*dark) @ (expm(3.*on) @ m._initial(None))
        # SolveTimeInterval sums the first value with unit weight, then
        # right endpoints weighted by dt. Excited population is negligible
        # at first readout following 290 ns in the dark.
        dt = .35/samples
        u = expm(dt*on)
        r = row.copy()
        v = row.copy()
        for _ in range(samples):
            v = v @ u
            r += dt*v
        y.append(_delayed(dark[None], x[None, :, None], r[None, None], GRID, np)[0].real)
    return np.array(y)


def sequence(index=3, *, pump=None, wait=.29, factor=1.):
    rates = PARAMETERS[index]*factor
    m = nitrogen15(rates=Rates(*rates))
    k = .35*rates[0] if pump is None else pump*factor
    return OpticalFID(m, k, 3., (0., .35), wait_us=wait)


def check_archive(folder, limit=None):
    a = data(folder, 'Data_Simulation', 'FIG_2_A')
    b = a['Bfield'].reshape(-1, 3)[:limit]*1.e-4
    y = historical(b)
    pred = archived_spectrum(y)
    ref = np.array([a['Fourier_'+k].ravel()[:limit] for k in ['freq', 'contrast', 'abs']])
    print('archive max errors frequency, contrast, amplitude', np.max(abs(pred-ref), axis=1))
    print('archive RMS errors', np.mean((pred-ref)**2, axis=1)**.5)
    print('first and last', pred[:, 0], ref[:, 0], pred[:, -1], ref[:, -1])
    return np.r_[ref, pred]


def trace_data(folder, backend):
    raw = data(folder, 'Data_Raw', 'shfsg_20220515_012')['smSHFSG_savePULSED']['PULSED']['Data']
    plot = data(folder, 'Data_Processed_Ready_To_Plot', 'FIG_1_A')
    t = raw['xAxis']*1.e-3
    if not np.allclose(t, plot['dataX']*1.e6):
        raise ValueError('unexpected trace axis')
    y = raw['Counts']/np.mean(raw['Counts'])

    def fit(counts, order):
        # Joint drift and harmonic regression, linear in all but frequency.
        def residual(freq):
            phase = 2*np.pi*t*freq
            terms = np.polynomial.legendre.legvander(t/t[-1]*2.-1., order)
            x = np.column_stack([np.cos(phase), np.sin(phase), terms])
            return counts-x @ np.linalg.lstsq(x, counts, rcond=None)[0]

        result = least_squares(residual, [.251], gtol=1.e-14)
        sd = np.linalg.norm(result.fun)/np.linalg.norm(result.jac)/np.sqrt(len(t)-4-order)
        return result.x[0]*1.e3, sd*1.e3, rms(result.fun)

    print('Fig. 1b processed fit and std kHz', plot['fitValues'][1]*1.e-3)
    print('processed independent fit', *fit(plot['dataY'], 0))
    print('raw with sixth-order drift', *fit(y, 6))
    print('raw without drift', *fit(y, 0))
    bx = np.array([540.*np.sin(np.pi/180), 10.6])
    bz = np.sqrt(540.**2-bx**2)
    print('540 G transverse, VV, exact', bx, van_vleck(bx, bz), exact(bx, bz))
    b = np.column_stack([bx, np.zeros(2), bz])*1.e-4
    fid = sequence(wait=5.).run(b, t, backend=backend)
    for j, photons in enumerate(fid.photons):
        print('optical frequency', bx[j], *fit(photons, 0))
    return np.array([t, raw['Counts'], plot['dataY'], *fid.photons])


def measured(folder):
    """Recover the full angle map in acquisition order from the raw shots."""
    with zipfile.ZipFile(folder/'Data_Raw.zip') as archive:
        keys = sorted(k for k in archive.namelist() if k.startswith('Data_Raw/shfsg_2022082'))
        if (len(keys) != 961 or not keys[0].endswith('20220823_022.mat')
                or not keys[-1].endswith('20220827_038.mat')):
            raise ValueError('unexpected acquisition filenames')
        counts = []
        t = np.arange(101)*.96
        for key in keys:
            a = loadmat(io.BytesIO(archive.read(key)), simplify_cells=True)
            shot = a['smSHFSG_savePULSED']['PULSED']['Data']
            np.testing.assert_allclose(t, shot['xAxis']*1.e-3)
            counts.append(shot['Counts'])
        return t, np.asarray(counts)


def compare_map(folder, backend):
    plot = data(folder, 'Data_Processed_Ready_To_Plot', 'FIG_2_B')
    calibration = data(folder, 'Data_Processed_Ready_To_Plot', 'BfieldMap')
    bx, bz = [calibration[k].ravel() for k in ['B_perp', 'B_z']]
    b = np.column_stack([bx, np.zeros_like(bx), bz])*1.e-4
    np.testing.assert_allclose(bx, plot['dataX_freq'])
    freq, amp = plot['dataY_freq'], plot['dataY_amp']*.01
    t, counts = measured(folder)
    recovered = archived_spectrum(counts, t, 21, (225., 300.))
    valid = freq > 0.
    print('raw map shape and accepted frequencies', counts.shape, valid.sum())
    print('raw recovery max contrast / frequency error',
          max(abs(recovered[1]-amp)), max(abs(np.where(recovered[1] >= .01, recovered[0], 0.)-freq)))
    print('recorded peak contrast, position in G', amp.max(), bx[amp.argmax()])
    full = exact(bx, bz)
    vv = van_vleck(bx, bz)
    a = data(folder, 'Data_Simulation', 'FIG_3_B')
    print('exact and VV vs deposited (max kHz)',
          max(abs(full[np.argsort(bx)]-a['FreqNumerics'])),
          max(abs(vv[np.argsort(bx)]-a['FreqVanVleck'])))
    print('frequency RMS kHz bare, exact and VV',
          *[rms((f-freq)[valid]) for f in (GI*bz*1.e3, full, vv)])
    # Compare an unscaled model with each measurement under the same
    # analysis. A single fitted gain is a separate shape diagnostic.
    result = dict(fields=b, count_time=t, counts=counts, measured=recovered,
                  static=np.array([freq, amp, full, vv]))
    for key, fid in [('paper', sequence()), ('long_wait', sequence(wait=5.)),
                     ('scaled', sequence(pump=PUMP, factor=2*np.pi))]:
        out = fid.run(b, t, backend=backend)
        peak, contrast, _ = archived_spectrum(out.photons, t, 21, (225., 300.))
        fit = (amp @ contrast)/(contrast @ contrast)
        print(key, 'shelf mean, peak contrast / B, RMS, scale, scaled RMS, freq RMS kHz',
              out.shelf_probability.mean(), contrast.max(), bx[contrast.argmax()],
              rms(contrast-amp), fit, rms(contrast*fit-amp), rms((peak-freq)[valid]))
        result[key] = out.photons
    return result


def controls():
    b = field(533., np.rad2deg(np.arcsin(np.arange(0., 20.1, 2.)/533.)))
    comparison = []
    for changes in ({}, {'samples': 350}, {'samples': 350, 'pump': .35*63.2},
                    {'projected': False}, {'projected': False, 'rate_factor': 1.}):
        photons = historical(b, **changes)
        _, contrast, _ = archived_spectrum(photons)
        comparison.append(contrast)
        print('source control', changes, 'peak, max deviation from archive',
              contrast.max(), abs(contrast-comparison[0]).max())
    return np.array(comparison)


def rate_scan(backend):
    bx = np.arange(0., 20.1, .25)
    b = field(533., np.rad2deg(np.arcsin(bx/533.)))
    amplitude = []
    for i in range(len(PARAMETERS)):
        out = sequence(i, wait=5.).run(b, GRID, backend=backend)
        freq, contrast = out.spectrum(nfft=1111)
        peak = np.max(contrast[:, (freq > .15) & (freq < .35)], axis=1)
        amplitude.append(peak)
        print('set', i+1, 'peak B, contrast', bx[peak.argmax()], max(peak))
    return np.array([bx, *amplitude])


def molecular(backend):
    from benchmarks.aniso_odmr import nh_tensors, RATES

    es = _triplet(1420., 28025., 1., .403761*MU_N_MHZ_T, 0.)
    b = field(23350., .02)
    t = np.arange(128)*.001
    signals = []
    for gs in nh_tensors():
        m = Polarizer(gs, es, RATES)
        seq = OpticalFID(m, 5., 3., (0., .35), wait_us=5.)
        signals.append(seq.run(b, t, backend=backend).photons[0])
    print('NH count range, max delta', np.ptp(signals[0]), max(abs(signals[0]-signals[1])))
    return np.array([t, *signals])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--zenodo', type=Path, help='directory containing original data ZIPs')
    parser.add_argument('--source-check', action='store_true', help='CPU archive diagnostics')
    parser.add_argument('--nh', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.source_check and not args.zenodo:
        parser.error('source check requires --zenodo')
    results = dict(rates=rate_scan(args.backend))
    if args.zenodo:
        results['trace'] = trace_data(args.zenodo, args.backend)
        results.update(compare_map(args.zenodo, args.backend))
    if args.source_check:
        results['archive'] = check_archive(args.zenodo)
        results['controls'] = controls()
    if args.nh:
        results['nh'] = molecular(args.backend)
    if args.output:
        np.savez(args.output, **results)


if __name__ == '__main__':
    main()
