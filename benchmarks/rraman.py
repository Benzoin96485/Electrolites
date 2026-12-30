"""Extract and replay ORCA 7 ESD(RR) data without fitting spectral amplitudes."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist

from benchmarks.vibrations import hessian_data, inputs, scf_driver, write_fixture
from electrolites import rraman

DATA = Path(__file__).with_name('data')/'rraman_orca7.json'


def _shifts(freq):
    i, j = np.triu_indices(len(freq))
    return np.r_[freq, freq[i]+freq[j]]


def read_hessian(path, deck, filename):
    hess = (path/filename).read_text()

    def rows(section):
        return hess.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()[1:]

    return hessian_data(path, deck, rows)


def surface_data(path):
    """Read the molecular inputs and printed harmonic model of an ESD calculation."""
    text = (path/'calc.out').read_text()
    if ('Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text
            or 'ORCA ESD FINISHED WITHOUT ERROR' not in text):
        raise ValueError(f'incomplete ORCA calculation in {path}')
    deck = (path/'calc.inp').read_text()
    case = read_hessian(path, deck, 'gs.hess')
    data = text.split('The K vector (dimensionless) is:')[1]
    k = data.split('----\n')[1].split('\n\n')[0]
    k = [float(s.split()[1]) for s in k.splitlines() if s.strip()]
    block = data.split('Reference transition dipole (x,y,z):')[1]
    dipole = block.split('Reference transition magnetic dipole')[0].split('\n\n')[0]
    mu = [float(v) for v in re.findall(r'\(\s*([-+0-9.eE]+)\s', dipole)]
    n = len(k)
    freq = np.array(case['frequency'][-n:])
    if len(mu) != 3 or np.any(freq <= 0) or n not in (3*len(case['mass'])-6, 3*len(case['mass'])-5):
        raise ValueError(f'invalid mode or dipole data in {path}')
    kind = re.search(r'lines (\w+)', deck)[1]
    gamma = 0. if kind.startswith('gauss') else float(data.split('Homogeneous linewidth is:')[1].split()[0])
    sigma = 0. if kind == 'lorentz' else float(data.split('Inhomogeneous linewidth is:')[1].split()[0])
    case.update(mode_frequency=freq.tolist(), displacement=k, transition_dipole=mu,
                e00=float(data.split('0-0 energy difference:')[1].split()[0]),
                gamma=gamma, sigma=sigma, lines=kind, intensity='rrintens true' in deck,
                warning='K*K value is too large' in text)
    if 'HESSFLAG AHAS' in deck:
        table = text.split('The J matrix is:')[1].strip().splitlines()[1:n+1]
        es = text.split('The ES frequencies are:')[1].strip().splitlines()[:3*len(case['mass'])]
        case.update(duschinsky=[list(map(float, row.split()[1:])) for row in table],
                    excited_frequency=[float(row.split()[1]) for row in es[-n:]],
                    es=read_hessian(path, deck, 'es.hess'),
                    adiabatic_cm=float(data.split('Adiabatic energy difference:')[1].split()[0]))
    else:
        case.update(state=int(re.search(r'iroot (\d+)', deck)[1]), tda='tda true' in deck,
                    relaxation=float(text.split('total reorganization energy is:')[1].split()[0]))
    return case


def extract(path):
    """Read one order-two ESD reference, retaining the two Raman orders separately."""
    case = surface_data(path)
    freq = np.array(case['mode_frequency'])
    deck = case['input']
    # Sample at each harmonic line and on both flanks. Retain the actual
    # ORCA grid and channel values, even at dark or overlapping bands.
    samples = np.unique((_shifts(freq)[:, None]+np.array([-5., 0., 5.])).ravel())
    lasers = list(map(int, re.search(r'lasere ([\d,]+)', deck)[1].split(',')))
    profiles = []
    for laser in lasers:
        spec = np.loadtxt(path/f'calc.spectrum.{laser}', skiprows=1)
        index = np.rint(samples*(len(spec)-1)/spec[-1, 0]).astype(int)
        if (spec.shape[1] != 4 or index.min() < 0 or index.max() >= len(spec)
                or not np.allclose(spec[:, 1], spec[:, 2:].sum(axis=1), rtol=2e-6, atol=0)):
            raise ValueError(f'invalid or out-of-range spectrum in {path}')
        sample = spec[index]
        if profiles and not np.array_equal(case['grid'], sample[:, 0]):
            raise ValueError(f'inconsistent laser grids in {path}')
        case['grid'] = sample[:, 0].tolist()
        profiles.append(sample[:, 2:].tolist())
    case.update(laser=lasers, profiles=profiles)
    return case


def run(case, *, electronic=False, gpu=False, native=False, spectral_backend='cpu'):
    """Select the printed-mode replay or an independent electronic calculation."""
    options = {k: case[k] for k in ('laser', 'gamma', 'sigma')}
    if not electronic:
        for key in ('duschinsky', 'excited_frequency'):
            if key in case:
                options[key] = case[key]
        return rraman.spectrum(case['mode_frequency'], case['displacement'], case['e00'],
                               case['transition_dipole'], backend=spectral_backend, **options)
    mol, h, mass = inputs(case)
    if 'es' in case:
        excited, he, _ = inputs(case['es'])
        return rraman.adiabatic_hessians(mol, h, excited, he,
                                         case['adiabatic_cm']/nist.HARTREE2WAVENUMBER,
                                         case['transition_dipole'], mass=mass, backend=spectral_backend, **options)
    td = td_driver(case, mol, gpu=gpu)
    return rraman.resonance_raman(td, case['state'], hessian=None if native else h,
                                  mass=mass, spectral_backend=spectral_backend, **options)


def td_driver(case, mol, *, gpu):
    """Converge the same response window for the ESD electronic benchmarks."""
    mf = scf_driver(case, mol, gpu=gpu, level=7)
    if case['tda']:
        td = mf.TDA()
    else:
        td = mf.TDDFT() if hasattr(mf, 'xc') else mf.TDHF()
    td.conv_tol = 1e-7
    td.max_cycle = 150
    td.nstates = 3
    if gpu:
        td.lindep = 1e-18
    td.kernel()
    return td


def _profile(case, result, frequency):
    # ORCA 7's default RRSLINEW 10 output has unit-height Lorentzian
    # (FWHM 10), Gaussian (sigma 10) or product peaks. Use the grid value
    # of the scattered photon energy for the RRINTENS output channel.
    grid = np.array(case['grid'])
    delta = grid[:, None]-frequency
    line = np.ones_like(delta)
    if case['lines'] != 'gaussian':
        line /= 1 + (delta/5)**2
    if case['lines'] != 'lorentz':
        line *= np.exp(-.5*(delta/10)**2)
    n = len(case['mode_frequency'])
    y = result['activity']/(2*np.pi)**2
    spec = np.stack((y[:, :n] @ line[:, :n].T, y[:, n:] @ line[:, n:].T), axis=-1)
    if case['intensity']:
        spec *= (result['laser'][:, None, None]-grid[None, :, None])**4
    return spec


def compare(case, result):
    """Keep errors in electronic energies, stick heights and sampled profiles separate."""
    target = np.array(case['profiles'])
    center = _shifts(np.array(case['mode_frequency']))
    common = _profile(case, result, center)
    native = _profile(case, result, result['frequency'])

    def scale(y):
        return y.sum(axis=-1).max(axis=1)[:, None, None]

    def shape(y):
        return float(abs(y/scale(y)-target/scale(target)).max())

    metrics = dict(e00=abs(result['e00']-case['e00']),
                   frequency=float(abs(result['mode_frequency']-case['mode_frequency']).max()),
                   shape=shape(common), profile=shape(native),
                   excitation=float(abs(common/common.max()-target/target.max()).max()))
    if not case['intensity']:
        metrics['scale'] = float((abs(common-target)/scale(target)).max())
    if 'reorganization_energy' in result:
        metrics['relaxation'] = abs(result['reorganization_energy']-case['relaxation'])
    if 'duschinsky' in result:
        # Each normal mode carries an arbitrary sign.
        metrics['mixing'] = float(abs(abs(result['duschinsky'])-np.abs(case['duschinsky'])).max())
        metrics['displacement'] = float(abs(abs(result['displacement'])-np.abs(case['displacement'])).max())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--case', action='append')
    parser.add_argument('--electronic', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--spectral-backend', choices=('cpu', 'gpu'), default='cpu',
                        help='select the spectral integrator independently of electronic structure')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--native-hessian', action='store_true')
    args = parser.parse_args()
    if args.extract:
        rows = {p.name: extract(p) for p in sorted(args.extract.iterdir()) if p.is_dir()}
        write_fixture(args.data, dict(version='ORCA 7.0.0', cases=rows))
        return
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    rows = json.loads(args.data.read_text())['cases']
    electronic = args.electronic or args.gpu or args.native_hessian
    for name in args.case or rows:
        row = rows[name]
        result = run(row, electronic=electronic, gpu=args.gpu, native=args.native_hessian,
                     spectral_backend=args.spectral_backend)
        print(json.dumps(dict(case=name, backend=result.get('backend', 'modes'),
                              spectral_backend=result['spectral_backend'],
                              **compare(row, result))), flush=True)


if __name__ == '__main__':
    main()
