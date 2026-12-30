"""Compare harmonic absorption, fluorescence and photon rates with ORCA 7 ESD."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist
from scipy.signal import find_peaks

from benchmarks import rraman
from benchmarks.vibrations import inputs, write_fixture
from electrolites import vibronic

DATA = rraman.DATA.with_name('vibronic_orca7.json')
_CHANNELS = {'absorption': 'ABS', 'fluorescence': 'FLUOR'}
_JOULE = nist.HARTREE2J/nist.HARTREE2WAVENUMBER


def _profile(path, surface, channel):
    model = rraman.surface_data(path)
    deck = model['input']
    text = (path/'calc.out').read_text()
    if f'ESD({_CHANNELS[channel]})' not in deck:
        raise ValueError(f'wrong channel in {path}')
    for key in ('mass', 'atoms', 'bohr', 'hessian_upper', 'mode_frequency', 'e00', 'tda', 'state'):
        if model.get(key) != surface.get(key):
            raise ValueError(f'inconsistent {key} in {path}')
    if 'es' in surface and model['es']['hessian_upper'] != surface['es']['hessian_upper']:
        raise ValueError(f'inconsistent excited Hessian in {path}')
    if channel == 'absorption' and model['displacement'] != surface['displacement']:
        raise ValueError(f'inconsistent displacement in {path}')
    spec = np.loadtxt(path/'calc.spectrum', skiprows=1)
    x, y, fc, ht = spec.T
    if (not np.isfinite(spec).all() or not np.allclose(x, np.linspace(x[0], x[-1], len(x)), atol=2e-6, rtol=0)
            or np.max(abs(y-fc-ht)) > 2e-6*y.max() or x[0] <= 0 or x[-1] <= x[0]):
        raise ValueError(f'invalid spectrum in {path}')

    def number(key):
        return float(text.split(key)[1].split()[0])

    info = dict(npoints=int(number('Number of points:')), grid=[x[0], x[-1], len(x)])
    if channel == 'fluorescence':
        info['rate'] = number('calculated fluorescence rate constant is')
    if 'doht true' in deck:
        block = text.split('The first order derivatives per mode are:')[1].split('Real part:')[1]
        n = len(model['mode_frequency'])
        rows = block.strip().splitlines()[1:n+1]
        info.update(dipole=model['transition_dipole'], derivative=[list(map(float, row.split()[1:])) for row in rows])
    params = dict(temperature=number('Temperature used:'), gamma=model['gamma'], sigma=model['sigma'])
    return deck, params, info, y


def _translations(fine, coarse, surface):
    """Keep both reported H2 HT signs under a rigid shift of the entire molecule."""
    origin = np.array(surface['bohr'])
    rows = []
    for path in sorted(fine.glob('h2-*')):
        xyz = rraman.surface_data(path)['bohr']
        delta = xyz-origin
        if not np.allclose(delta, [0, 0, delta[0, 2]], rtol=0, atol=2e-12):
            raise ValueError(f'nonrigid translation in {path}')
        shifted = dict(surface, bohr=xyz)
        _, params, hi, _ = _profile(path, shifted, 'fluorescence')
        _, control, lo, _ = _profile(coarse/path.name, shifted, 'fluorescence')
        if (params != control or hi['npoints'] != 2*lo['npoints']
                or any(hi[k] != lo[k] for k in ('grid', 'dipole', 'derivative'))):
            raise ValueError(f'inconsistent translated pair in {path}')
        rows.append(dict(shift_bohr=float(delta[0, 2]), dipole_z=hi['dipole'][2],
                         derivative_z=hi['derivative'][0][2], rate=hi['rate'], coarse_rate=lo['rate']))
    if not rows:
        raise ValueError('no translated calculations')
    return rows


def _samples(y):
    # Sample the entire window, peak centers and the steepest flanks.
    # A small error in transition energy is most visible on the flanks.
    indices = [np.linspace(0, len(y)-1, 65).round()]
    for signal, offsets in ((y, [-10, -3, 0, 3, 10]), (abs(np.gradient(y)), [-1, 0, 1])):
        peaks = find_peaks(signal, height=signal.max()*1e-3)[0]
        peaks = peaks[np.argsort(-signal[peaks], kind='stable')[:16]]
        indices.append((peaks[:, None]+offsets).ravel())
    index = np.unique(np.concatenate(indices).astype(int))
    return index[(index >= 0) & (index < len(y))]


def extract(directory, coarse, translations=None, full_grid=False):
    """Check paired time grids against their shared ESD(RR) molecular inputs."""
    surfaces = json.loads(rraman.DATA.read_text())['cases']
    rows = {}
    for p in sorted(directory.glob('*-ABS*')):
        name, suffix = p.name.split('-ABS')
        row = dict(surface=name)
        for channel, kind in _CHANNELS.items():
            folder = f'{name}-{kind}{suffix}'
            deck, params, info, y = _profile(directory/folder, surfaces[name], channel)
            other, control, low, y0 = _profile(coarse/folder, surfaces[name], channel)
            if (params != control or any(row.get(k, v) != v for k, v in params.items())
                    or re.sub(r'npoints \d+', f"npoints {low['npoints']}", deck) != other
                    or info['grid'] != low['grid'] or info['npoints'] <= low['npoints']):
                raise ValueError(f'inconsistent convergence pair for {folder}')
            index = np.arange(len(y)) if full_grid else _samples(y)
            info.update(input=deck, index=index.tolist(), values=y[index].tolist(),
                        coarse_values=y0[index].tolist(), coarse_npoints=low['npoints'])
            if 'rate' in info:
                info['coarse_rate'] = low['rate']
            row.update(params)
            row[channel] = info
        rows[name+suffix] = row
    if not rows:
        raise ValueError('missing ESD reference pairs')
    if translations:
        rows['h2-ht']['translations'] = _translations(*translations, surfaces['h2'])
    return dict(version='ORCA 7.0.0', cases=rows)


def cases(path=DATA):
    rows = json.loads(path.read_text())['cases']
    surfaces = json.loads(rraman.DATA.read_text())['cases']
    return {name: dict(row, model=surfaces[row['surface']]) for name, row in rows.items()}


def run(row, *, electronic=False, gpu=False, native=False, spectral_backend='cpu'):
    """Evaluate the two ORCA windows with one electronic reference."""
    model = row['model']
    options = {key: row[key] for key in ('temperature', 'gamma', 'sigma')}
    if electronic:
        mol, h, mass = inputs(model)
        if 'es' in model:
            excited, he, _ = inputs(model['es'])
        else:
            td = rraman.td_driver(model, mol, gpu=gpu)

    results = {}
    for channel in ('fluorescence', 'absorption'):
        target = row[channel]
        ht = 'derivative' in target
        kw = dict(options, grid=np.linspace(*target['grid']))
        if ht:
            kw['dipole_origin'] = 'ground' if channel == 'fluorescence' else 'excited'
        if not electronic:
            freq = np.array(model['mode_frequency'])
            if ht:
                kw['dipole_derivative'] = (np.array(target['derivative'])
                                           * np.sqrt(nist.HARTREE2WAVENUMBER/freq[:, None]))
            for key in ('excited_frequency', 'duschinsky'):
                if key in model:
                    kw[key] = model[key]
            r = vibronic.spectrum(freq, model['displacement'], model['e00'],
                                  target.get('dipole', model['transition_dipole']), backend=spectral_backend, **kw)
        elif 'es' in model:
            r = vibronic.adiabatic_hessians(mol, h, excited, he, model['adiabatic_cm']/nist.HARTREE2WAVENUMBER,
                                             model['transition_dipole'], mass=mass, backend=spectral_backend, **kw)
        elif not results or ht:
            r = vibronic.from_td(td, model['state'], mass=mass, hessian=None if native else h,
                                  ht_step=.01 if ht else None, spectral_backend=spectral_backend, **kw)
        else:
            ref = results['fluorescence']
            r = vibronic.spectrum(ref['mode_frequency'], ref['displacement'], ref['e00'],
                                  ref['transition_dipole'], backend=spectral_backend, **kw)
        results[channel] = r
    return results


def compare(row, results):
    """Report raw discrepancies and a separate inverse-time-grid extrapolation."""
    metrics = dict(e00=abs(results['fluorescence']['e00']-row['model']['e00']))
    for channel in _CHANNELS:
        target = row[channel]
        y = np.array(target['values'])
        # ORCA writes fluorescence in photon rate times photon wavenumber.
        pred = results[channel][channel][target['index']]/(_JOULE if channel == 'fluorescence' else 1.)
        ratio = target['npoints']/target['coarse_npoints']
        limit = y+(y-target['coarse_values'])/(ratio-1)
        metrics[channel] = float(abs(pred-y).max()/y.max())
        metrics[channel+'_shape'] = float(abs(pred/pred.max()-y/y.max()).max())
        metrics[channel+'_limit'] = float(abs(pred-limit).max()/limit.max())
        if channel == 'fluorescence':
            k = target['rate']
            k_limit = k+(k-target['coarse_rate'])/(ratio-1)
            rate = results[channel]['radiative_rate']
            metrics.update(rate=abs(rate/k-1), rate_limit=abs(rate/k_limit-1))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--coarse', type=Path)
    parser.add_argument('--translations', type=Path, nargs=2, metavar=('FINE', 'COARSE'))
    parser.add_argument('--full-grid', action='store_true', help='retain all spectrum points during extraction')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--case', action='append')
    parser.add_argument('--electronic', action='store_true')
    parser.add_argument('--gpu', action='store_true', help='use GPU electronic structure')
    parser.add_argument('--spectral-backend', choices=('cpu', 'gpu'), default='cpu',
                        help='select the profile integrator independently of the electronic driver')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--native-hessian', action='store_true')
    args = parser.parse_args()
    if args.extract:
        if not args.coarse:
            parser.error('--extract requires --coarse')
        write_fixture(args.data, extract(args.extract, args.coarse, args.translations, args.full_grid))
        return
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    rows = cases(args.data)
    for name in args.case or rows:
        row = rows[name]
        results = run(row, electronic=args.electronic or args.gpu or args.native_hessian,
                      gpu=args.gpu, native=args.native_hessian, spectral_backend=args.spectral_backend)
        print(json.dumps(dict(case=name, backend=results['fluorescence'].get('backend', 'modes'),
                              spectral_backend=results['fluorescence']['spectral_backend'],
                              **compare(row, results))), flush=True)


if __name__ == '__main__':
    main()
