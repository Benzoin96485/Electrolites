"""Acetonitrile magnetometry and photo-CIDNP transfer in benzoquinone."""
import argparse
from pathlib import Path

import numpy as np

from electrolites.aniso_zulf import ZULF

X, Y, Z = np.eye(3)
H, C, N = 5.58569468, 1.4048236, -.56637768


def benzoquinone(pair=False):
    # Table S1 of Sheberstov et al. Order C2, H2, H3, H5, H6.
    if pair:
        return ZULF([.5, .5], [C, H], {(0, 1): 168.70})
    j = {(0, 1): 168.70, (0, 2): -.85, (0, 3): -.73, (0, 4): 4.52,
         (1, 2): 10.16, (3, 4): 10.16, (1, 4): 2.59, (2, 3): 2.59}
    # Use relative shifts within each species, referenced to C2 or H2.
    return ZULF([.5]*5, [C]+[H]*4, j, shielding_ppm=[0., 0., -.001, -.003, -.003])


def transfer_controls(steps, backend):
    # Table S2, the other isotopomer. No directly bonded proton.
    j = {(0, 1): .34, (0, 2): 10.47, (0, 3): 10.47, (0, 4): .34,
         (1, 2): 10.16, (3, 4): 10.16, (1, 4): 2.59, (2, 3): 2.59}
    other = ZULF([.5]*5, [C]+[H]*4, j)
    for model, indices in ((other, (2, 3)), (benzoquinone(), (1,))):
        rho = sum(model.singlet(0, k) for k in indices)/len(indices)
        start = model.dephase(rho, 0.*Z)
        for duration in (0., .001, .01, .1, 1.):
            state = model.transfer(start, [0.*Z, 40.e-6*Z], duration, steps=steps, backend=backend)
            print('polarized pairs, ramp seconds, carbon', indices, duration, readout(model, state)[2])


def readout(model, density):
    detector = 1.4*Z
    protons = list(range(1, len(model.g_factors)))
    state = model.dephase(density, detector)
    pulse = model.pulse(state, Y, np.pi/2, sites=protons)
    spec = model.spectrum(pulse, detector, X, sites=protons)
    offsets = spec.frequency_hz-model.gamma_hz_t[1]*1.4
    sides = [spec.amplitude[abs(offsets-x) < 30.].real.sum() for x in (84.35, -84.35)]
    carbon = np.trace(model.moment(Z, sites=[0]) @ state).real/C
    return np.r_[np.array(sides)/H, carbon]


def ramp(model, start, steps, backend, tail=0.):
    rho = model.dephase(model.singlet(0, 1), start*Z)
    rho = model.transfer(rho, [start*Z, 40.e-6*Z], 1., steps=steps, backend=backend)
    if tail:
        rho = model.transfer(rho, [40.e-6*Z, .001*Z], tail, steps=steps, backend=backend)
    return readout(model, rho)


def acetonitrile(coupling_hz=-1.69):
    # Normalized mixture of X-A singlets with two unpolarized spectators.
    model = ZULF([.5]*4, [N, H, H, H], {(0, k): coupling_hz for k in range(1, 4)})
    state = sum(model.singlet(0, k) for k in range(1, 4))/3
    prep = model.transfer(state, [6.e-6*X, 6.e-6*X], .00086)
    return model, prep


def molecular(basis, backend='cpu'):
    from itertools import combinations
    from pyscf import dft, gto
    from electrolites import nmr
    # Illustrative C3v geometry. The two carbons are spinless.
    _verify(basis, '18274e38f4c9b25e16463437c3f90d81478c8dd89ffd0d7a798c7086d77eb480')
    atoms = [('N', (0., 0., 2.615)), ('C', (0., 0., 1.458)), ('C', (0., 0., 0.))]
    theta = np.deg2rad(110.)
    for phi in np.arange(3)*2*np.pi/3:
        vec = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
        atoms.append(('H', 1.089*vec))
    mol = gto.M(atom=atoms, basis=str(basis), verbose=0, max_memory=3800)
    mf = dft.RKS(mol, xc='b3lyp')
    mf.grids.level = 2
    if backend == 'gpu':
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-7)
    if not mf.converged:
        raise ArithmeticError('SCF did not converge')
    sites = [0, 3, 4, 5]
    print('SCF energy', mf.e_tot, 'AO count', mol.nao)
    shielding = nmr.shielding(mf, atoms=sites)
    print('GIAO shieldings', shielding['isotropic'])
    j = nmr.spin_spin(mf, list(combinations(sites, 2)), g_factors={0: N})
    model = ZULF.from_nmr(j, sites, [.5]*4, shielding=shielding)
    print('J/Hz', model.couplings_hz, 'effective gamma', model.gamma_hz_t)
    state = sum(model.singlet(0, k) for k in range(1, 4))/3
    rho = model.transfer(state, [6.e-6*X, 6.e-6*X], .00086, backend=backend)
    spec = model.spectrum(rho, np.zeros(3), X, cutoff=1.e-6)
    print('strong zero-field lines', spec.frequency_hz, abs(spec.amplitude))


_FILES = {
    'OPM0.h5': '93c83ed76e6159155f651d6d3707d82fa6390dd7790549395ef990deb9075062',
    'OPM10.h5': '511682758d1253ed0284ec7a2dc95af915bb24e001e407fc4f8bc965bcadf180',
    'OPM40.h5': '492833a47c06e524469b050f46932ef61f7358d3532dd516c04bf3e6a0ca78ec',
    'NV0.h5': 'ce639ac6e5c0725b6650685d3cd195306c02ca45f281df6744965922cffbcddf',
    'NV10.h5': '03607483a8231f1d0f7520c2656fe5e0491344422c30108622dc0474a5cc3c2b',
    'NV40.h5': 'b38a4ab08406a8276f95d7ddba9633f1b63631494f1f9f89f9e27eb294a3f203',
    'sim0.csv': 'f983ce5abcbd0a104ab9d5c8338421f41263aa842e0d9b60d282aa5e72ebbcdb',
    'sim10.csv': 'e3dec50ac8c93dc124afdd0476c0abf736bb42902ca590456847616221f0f420',
    'sim40.csv': 'b06b1fb713f6b0fb1948408367f4f4c2a5d109aa78773d1f8822f759f4e1b6d3',
}


def _verify(path, reference):
    from hashlib import sha256
    with open(path, 'rb') as f:
        check = sha256()
        while chunk := f.read(2**20):
            check.update(chunk)
    if check.hexdigest() != reference:
        raise ValueError(f'unexpected input version at {path}')


def download(root, include_nv):
    """Fetch only the public Fig. 3 data files from the authors' Figshare link."""
    from urllib.parse import quote
    from urllib.request import urlopen
    from shutil import copyfileobj
    link = 'https://seafile.rlp.net/d/7a66ce64a0d64d83933a/files/?p='
    root.mkdir(parents=True, exist_ok=True)
    for b in (0, 10, 40):
        label = f'{b} nT' if b else 'zero field'
        for key in ('OPM', 'NV', 'sim'):
            if key == 'NV' and not include_nv:
                continue
            if key == 'sim':
                file = {0: 'simulation data FD zero field .csv',
                        10: 'simulation data FD 10 nT field .csv', 40: 'simulation data FD 40 nT.csv'}[b]
            else:
                file = f'30 percent 15N labelled acetonitrile, {label} ({key}).h5'
            path = root/f'{key}{b}{Path(file).suffix}'
            if not path.exists():
                url = link+quote('/data for each figure/figure 3/'+file, safe='')+'&dl=1'
                with urlopen(url, timeout=120) as response, path.open('xb') as out:
                    copyfileobj(response, out)
            _verify(path, _FILES[path.name])


def _load(root, key, b):
    import h5py
    file = root/f'{key}{b}.h5'
    _verify(file, _FILES[file.name])
    with h5py.File(file, 'r') as f:
        if key == 'OPM':
            return f['X'][()], float(f.attrs['sampling_rate'])
        data = []
        ids = []
        for group in f:
            channel = f[group]['dev1220/demods/0/sample.x.avg']
            row = channel['chunkheader'][0]
            if row['dataloss'] or row['gridrepetitions'] != 1:
                raise ValueError('unexpected LabOne averaging or data loss')
            ids.append(row['triggernumber'])
            data.append(channel['value'][()])
            dt = row['gridcoldelta']
        print('NV', b, 'n, samples, seconds, missing trigger numbers', len(data), len(data[0]),
              len(data[0])*dt, sorted(set(range(int(max(ids))+1))-set(ids)))
        return np.mean(data, axis=0), 1./dt


def _peaks(y, fs):
    from scipy.signal import find_peaks
    # Common time cut, rectangular window and 0.005 Hz padded spacing.
    y = y[int(fs*.1):int(fs*40)]
    size = round(200*fs)
    amp = abs(np.fft.rfft(y-y.mean(), n=size))[:1301]
    indices = find_peaks(amp, distance=14)[0]
    indices = indices[indices >= 160]
    return np.array(sorted(indices, key=lambda p: -amp[p])[:12])*fs/size


def measured(root, include_nv):
    model, state = acetonitrile()
    for b in (0, 10, 40):
        q = model.spectrum(state, b*1.e-9*Y, X)
        # Use the same absolute cutoff for all field values.
        strong = q.frequency_hz[abs(q.amplitude) > .2]
        print('model Hz', b, strong)
        for key in ('OPM', 'NV') if include_nv else ('OPM',):
            peaks = _peaks(*_load(root, key, b))
            d = abs(peaks[:, None]-strong)
            nearest = peaks[d.argmin(axis=0)]
            print(key, b, 'peaks Hz', np.round(peaks, 4), 'nearest', np.round(nearest, 4),
                  'deviation', np.round(nearest-strong, 4))


def _fit_zero(time, signal):
    from scipy.optimize import least_squares

    def residual(x):
        j, rate, a, b, c, d, dc = x
        phase = 2*np.pi*j*time
        y = (a*np.sin(phase)+b*np.sin(2*phase)+c*np.cos(phase)+d*np.cos(2*phase)+dc)
        return y*np.exp(-rate*time)-signal

    f = least_squares(residual, [1.69, .1, 1., 3., 0., 0., 0.])
    if not f.success:
        raise ArithmeticError('zero-field estimate failed')
    print('fit to simulated 0 nT trace, J magnitude, decay, residual SD', *f.x[:2], f.fun.std())
    return f.x[:2]


def simulated(root):
    scales = {}
    for b in (0, 10, 40):
        file = root/f'sim{b}.csv'
        _verify(file, _FILES[file.name])
        t, ref = np.loadtxt(file, skiprows=1, delimiter=',').T
        if not b:
            j, decay = _fit_zero(t[::20], ref[::20])
        for coupling in (-1.69, -j):
            model, state = acetonitrile(coupling)
            raw = model.spectrum(state, b*1.e-9*Y, X, cutoff=1.e-10)
            y = raw.trace(t)*np.exp(-decay*t)
            if not b:
                scales[coupling] = (y @ ref)/(y @ y)
            err = scales[coupling]*y-ref
            print('simulated nT, J, scale, relative L2', b, coupling, scales[coupling],
                  np.linalg.norm(err)/np.linalg.norm(ref))


def experimental_bq(path):
    from pypdf import PdfReader
    _verify(path, '5b24af35ee100adf7d1967da2df72be21f40153f0f4c4c7aec97d568dc601b52')
    img = np.array(PdfReader(str(path)).pages[5].images[0].image.convert('RGBA'))
    for name, color, ymin, ymax in [('Earth', 1, 445, 610), ('ZULF', 0, 610, 800)]:
        crop = img[ymin:ymax].astype(int)
        signal = (crop[:, :, color]-crop[:, :, 2] > 20) & (crop[:, :, 3] > 0)
        for bounds in (((140, 175), (375, 409)), ((530, 554), (777, 799))):
            x = np.arange(75, 453) if bounds[0][0] < 450 else np.arange(495, 859)
            curve = {k: np.median(np.where(signal[:, k])[0])+ymin
                     for k in x if np.any(signal[:, k])}
            level = np.median(list(curve.values()))
            areas = []
            for lo, hi in bounds:
                a = np.array([level-curve[k] for k in range(lo, hi) if k in curve])
                areas.append((len(a), np.sum(a), a.min(), a.max()))
            print(name, 'pixel baseline, (count, area, min, max)', level, areas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='path to the Fig. 3 traces')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--nv', action='store_true', help='include 1.22 GB diamond data')
    parser.add_argument('--paper', type=Path, help='arXiv 2102.07664 PDF')
    parser.add_argument('--basis', type=Path, help='pcJ-1 basis from the method note')
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--ramp', type=int, help='maximum steps per ramp')
    args = parser.parse_args()
    if args.download:
        if not args.data:
            parser.error('--download requires --data')
        download(args.data, args.nv)
    if args.data:
        measured(args.data, args.nv)
        simulated(args.data)
    if args.paper:
        experimental_bq(args.paper)
    if args.basis:
        molecular(args.basis, args.backend)
    if args.ramp:
        transfer_controls(args.ramp, args.backend)
        for pair in [True, False]:
            model = benzoquinone(pair)
            print('pair only', pair, 'thermal', readout(model, model.thermal(1.4*Z, 298.)))
            for b in [0., 1.e-6, 40.e-6]:
                for n in (args.ramp//2, args.ramp):
                    both = [ramp(model, b, n, args.backend, t) for t in (0., .1)]
                    print('field T, steps, sudden, additional 0.1 s tail', b, n, *both)


if __name__ == '__main__':
    main()
