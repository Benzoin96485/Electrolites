"""Compare all three sublevels of ORCA 7 ESD(PHOSP) on two time grids."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist

from benchmarks.rraman import read_hessian
from benchmarks.vibrations import inputs, scf_driver, write_fixture
from benchmarks.vibronic import _samples
from electrolites import phosphorescence as ph

DATA = Path(__file__).with_name('data')/'phosphorescence_orca7.json'
_WN = nist.HARTREE2WAVENUMBER
_JOULE = nist.HARTREE2J/_WN


def _level(path):
    text = (path/'calc.out').read_text()
    deck = (path/'calc.inp').read_text()
    if ('ESD(PHOSP)' not in deck or 'Program Version 7.0.0' not in text
            or 'ORCA TERMINATED NORMALLY' not in text or 'ORCA ESD FINISHED WITHOUT ERROR' not in text):
        raise ValueError(f'incomplete ORCA 7 ESD(PHOSP) calculation in {path}')

    def number(key):
        return float(text.split(key)[1].split()[0])

    def table(key, count):
        lines = text.rsplit(key, 1)[1].strip().splitlines()[1:1+count]
        return [list(map(float, line.split()[1:])) for line in lines]

    data = text.split('The K vector (dimensionless) is:')[1].split('----\n')[1].split('\n\n')[0]
    k = [float(line.split()[1]) for line in data.splitlines() if line.strip()]
    n = len(k)
    mu = text.split('Reference transition dipole (x,y,z):')[1].split('Calculating correlation')[0]
    parts = re.findall(r'\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\)', mu)
    root = int(re.search(r'iroot (\d+)', deck)[1])
    energy, index = re.search(r'E\(SOC CIS\)\s*=\s*(\S+) Eh \(SOC Root\s+(\d+)\)', text).groups()
    if root != int(index) or len(parts) != 3 or not n:
        raise ValueError(f'invalid root or moments in {path}')
    level = dict(index=root, energy=float(energy)*_WN, rate=number('calculated phosphorescence rate constant is'),
                 dipole=np.array(parts, dtype=float).tolist())
    if 'doht true' in deck:
        level['derivative'] = np.stack([table(tag, n) for tag in ('Real part:', 'Image part:')], axis=-1).tolist()
    line = re.search(r'lines (\w+)', deck)[1]
    # ORCA can replace a low vibrational temperature by zero. The sublevel
    # average is external to ORCA and must use the requested temperature.
    # The output rounds DELE to 0.01 cm^-1. Preserve the input gap for
    # independent electronic calculations, particularly at low energies.
    gap = float(re.search(r'dele (\S+)', deck)[1])
    if abs(gap-number('Adiabatic energy difference:')) > .005001:
        raise ValueError(f'inconsistent adiabatic energy in {path}')
    common = dict(temperature=float(re.search(r'temp (\S+)', deck)[1]),
                  vibrational_temperature=number('Temperature used:'), e00=number('0-0 energy difference:'),
                  gamma=0. if line == 'gauss' else number('Homogeneous linewidth is:'),
                  sigma=0. if line == 'lorentz' else number('Inhomogeneous linewidth is:'),
                  adiabatic_cm=gap, triplet_displacement=k)
    if 'samefreq false' in deck:
        common['triplet_rotation'] = table('The J matrix is:', n)
    x, y, fc, ht = np.loadtxt(path/'calc.spectrum', skiprows=1).T
    if (not np.isfinite([x, y, fc, ht]).all() or np.max(abs(y-fc-ht)) > 3e-6*y.max()
            or not np.allclose(x, np.linspace(x[0], x[-1], len(x)), atol=2e-6, rtol=0.)):
        raise ValueError(f'invalid spectrum in {path}')
    common['grid'] = [x[0], x[-1], len(x)]
    return common, level, y, int(number('Number of points:'))


def extract(fine, coarse, full_grid=False):
    """Extract NAME-1 through NAME-3 in increasing spin-orbit energy order."""
    cases = {}
    for src in sorted(fine.glob('*-1')):
        name = src.name[:-2]
        deck = (src/'calc.inp').read_text()
        case = read_hessian(src, deck, 'gs.hess')
        nr = int(re.search(r'nroots (\d+)', deck)[1])
        text = (src/'calc.out').read_text().split('EXCITED STATES (TRIPLETS)')[0]
        roots = re.findall(r'^ +E\[ *\d+\] = +([-\d.]+)', text, re.M)[-nr:]
        if len(roots) != nr:
            raise ValueError(f'missing spin-free roots in {src}')
        rows, high, low = [], [], []
        for i in range(1, 4):
            pf, pc = (d/f'{name}-{i}' for d in (fine, coarse))
            info, level, y, nf = _level(pf)
            check, other, y0, nc = _level(pc)
            for p, count in ((pf, nf), (pc, nc)):
                expected = re.sub(r'iroot \d+', f"iroot {level['index']}", deck)
                expected = re.sub(r'npoints \d+', f'npoints {count}', expected)
                if ((p/'calc.inp').read_text() != expected or any(
                        (p/f).read_bytes() != (src/f).read_bytes() for f in ('gs.hess', 'es.hess'))):
                    raise ValueError(f'unmatched input in {p}')
            if info != check or any(case.get(k, v) != v for k, v in info.items()) or nf != 2*nc:
                raise ValueError(f'inconsistent grids in {pf}')
            case.update(info)
            level['coarse_rate'] = other.pop('rate')
            if any(level[k] != v for k, v in other.items()):
                raise ValueError(f'changed SOC state in {pc}')
            rows.append(level)
            high.append(y)
            low.append(y0)
        energies = [r['energy'] for r in rows]
        if np.any(np.diff(energies) < 0):
            raise ValueError(f'unordered sublevels in {src}')
        state = 1+int(np.argmin(abs(np.array(roots, float)*_WN-np.mean(energies))))
        if 'triplet_rotation' in case:
            case['triplet'] = read_hessian(src, deck, 'es.hess')
        idx = np.arange(len(y)) if full_grid else _samples(np.sum(high, axis=0))
        case.update(tda='tda true' in deck, state=state, nroots=nr, levels=rows, npoints=nf, coarse_npoints=nc,
                    index=idx.tolist(), values=np.array(high)[:, idx].tolist(),
                    coarse_values=np.array(low)[:, idx].tolist())
        cases[name] = case
    if not cases:
        raise ValueError('no phosphorescence controls')
    return dict(version='ORCA 7.0.0', cases=cases)


def _weights(row):
    energies = np.array([level['energy'] for level in row['levels']])
    delta = energies-energies.min()
    kt = nist.BOLTZMANN*row['temperature']/_JOULE
    pop = np.exp(-delta/kt) if kt else (delta == 0.)
    return pop/pop.sum()


def _complex(x):
    return x[..., 0]+1j*x[..., 1]


def run(row, *, electronic=False, gpu=False, native=False, measure='ground', resolve_splitting=False,
        spectral_backend='cpu'):
    """Replay printed modes or recompute the electronic state interaction."""
    options = {k: row[k] for k in ('temperature', 'gamma', 'sigma')}
    options.update(grid=np.linspace(*row['grid']), measure=measure)
    ht = 'derivative' in row['levels'][0]
    if electronic:
        mol, h, mass = inputs(row)
        mf = scf_driver(row, mol, gpu=gpu, level=7)
        if 'triplet' in row:
            tri, he, _ = inputs(row['triplet'])
            options.update(triplet_mol=tri, triplet_hessian=he, adiabatic_energy=row['adiabatic_cm']/_WN)
        return ph.run(mf, row['nroots'], state=row['state'], tda=row['tda'], hessian=None if native else h,
                      mass=mass, ht_step=.01 if ht else None, resolve_splitting=resolve_splitting,
                      spectral_backend=spectral_backend, **options)

    # ORCA prints Q_t = J Q_g + K for emission. Invert that relation
    # including both frequency factors before calling the ground-frame API.
    k = np.array(row['triplet_displacement'])
    freq = np.array(row['frequency'][-len(k):])
    if 'triplet' in row:
        ft = np.array(row['triplet']['frequency'][-len(k):])
        j = np.array(row['triplet_rotation'])
        options.update(excited_frequency=ft, duschinsky=np.linalg.inv(j))
        k = np.linalg.solve(j*np.sqrt(ft[:, None]/freq), k)
    if ht:
        d = _complex(np.array([v['derivative'] for v in row['levels']]))
        options['dipole_derivative'] = d*np.sqrt(_WN/freq[:, None])
    mu = _complex(np.array([v['dipole'] for v in row['levels']]))
    options['temperature'] = row['vibrational_temperature']
    return ph.spectrum(freq, -k, row['e00'], mu, populations=_weights(row), backend=spectral_backend, **options)


def compare(row, result):
    """Separate sublevel errors, thermal averaging and the time-grid diagnostic."""
    p = _weights(row)
    y = np.array(row['values'])
    k = np.array([v['rate'] for v in row['levels']])
    k0 = np.array([v['coarse_rate'] for v in row['levels']])
    pred = result['sublevel_phosphorescence'][:, row['index']]/_JOULE
    combined = result['populations'] @ pred
    ref = p @ y
    limit = p @ (2*y-row['coarse_values'])
    rate = result['radiative_rate']
    metrics = dict(e00=float(abs(result['e00']-row['e00']).max()),
                   populations=float(abs(result['populations']-p).max()),
                   profile=float(abs(combined-ref).max()/ref.max()),
                   sublevels=float(abs(pred-y).max()/y.max()),
                   rates=float(abs(result['sublevel_rates']-k).max()/k.max()),
                   rate=float(abs(rate/(p @ k)-1)),
                   profile_limit=float(abs(combined-limit).max()/limit.max()),
                   rate_limit=float(abs(rate/(p @ (2*k-k0))-1)))
    if 'soc_indices' in result:
        if list(result['soc_indices']) != [v['index'] for v in row['levels']]:
            raise ValueError('different SOC sublevels selected')
        metrics['splitting'] = float(abs(np.diff(result['soc_levels'])-np.diff(
            [v['energy'] for v in row['levels']])).max())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--coarse', type=Path)
    parser.add_argument('--full-grid', action='store_true')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--case', action='append')
    parser.add_argument('--electronic', action='store_true')
    parser.add_argument('--gpu', action='store_true', help='use GPU electronic structure')
    parser.add_argument('--spectral-backend', choices=('cpu', 'gpu'), default='cpu',
                        help='select the profile integrator independently of the electronic driver')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--native-hessian', action='store_true')
    parser.add_argument('--measure', choices=('normalized', 'ground'), default='ground')
    parser.add_argument('--resolve-splitting', action='store_true')
    args = parser.parse_args()
    if args.extract:
        if not args.coarse:
            parser.error('--extract requires --coarse')
        write_fixture(args.data, extract(args.extract, args.coarse, args.full_grid))
        return
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    rows = json.loads(args.data.read_text())['cases']
    electronic = args.electronic or args.gpu or args.native_hessian or args.resolve_splitting
    for name in args.case or rows:
        row = rows[name]
        r = run(row, electronic=electronic, gpu=args.gpu, native=args.native_hessian,
                measure=args.measure, resolve_splitting=args.resolve_splitting, spectral_backend=args.spectral_backend)
        print(json.dumps(dict(case=name, backend=r.get('backend', 'modes'), spectral_backend=r['spectral_backend'],
                              **compare(row, r))), flush=True)


if __name__ == '__main__':
    main()
