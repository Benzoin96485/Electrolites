"""Recompute ORCA 7 ESD(ISC) and ESD(IC) controls from electronic or printed inputs."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist

from benchmarks.rraman import read_hessian
from benchmarks.vibrations import inputs, scf_driver, write_fixture
from electrolites import nonradiative as nr

DATA = Path(__file__).with_name('data')/'nonradiative_orca7.json'
_WN = nist.HARTREE2WAVENUMBER


def _keyword(deck, key):
    match = re.search(rf'^\s*{key}\s+(\S+)', deck, re.M | re.I)
    if not match:
        raise ValueError(f'missing {key} keyword')
    return match[1].lower()


def _read(path, process, spin):
    deck = (path/'calc.inp').read_text()
    text = (path/'calc.out').read_text()
    if (f'ESD({process.upper()})' not in deck or 'Program Version 7.0.0' not in text
            or 'ORCA TERMINATED NORMALLY' not in text or 'ORCA ESD FINISHED WITHOUT ERROR' not in text):
        raise ValueError(f'incomplete ESD calculation in {path}')

    def number(key):
        return float(text.rsplit(key, 1)[1].split()[0])

    def rows(key):
        return text.split(key)[1].strip().split('\n\n')[0].splitlines()

    info = json.loads((path/'model.json').read_text())
    gap = float(_keyword(deck, 'dele'))
    if abs(number('Adiabatic energy difference:')-gap) > .005001:
        raise ValueError(f'inconsistent adiabatic gap in {path}')
    line = _keyword(deck, 'lines')
    k = text.split('The K vector (dimensionless) is:')[1].split('----\n')[1].split('\n\n')[0]
    k = [float(s.split()[1]) for s in k.splitlines() if s.strip()]
    info.update(e00=number('0-0 energy difference:'), adiabatic_cm=gap, initial_displacement=k,
                temperature=number('Temperature used:'), tda=_keyword(deck, 'tda') == 'true',
                nroots=int(_keyword(deck, 'nroots')), process=process,
                gamma=0. if line == 'gauss' else number('Homogeneous linewidth is:'),
                sigma=0. if line == 'lorentz' else number('Inhomogeneous linewidth is:'))
    if info['surface'] == 'ah':
        # In ESD(IC) the input ES.hess may still list the original
        # frequencies before projection at the displaced geometry.
        if process == 'ic':
            freq = rows('The ES frequencies are:')
            info['projected_frequency'] = [float(s.split()[1]) for s in freq[-len(k):]]
        lines = rows('The J matrix is:')[1:]
        info['initial_rotation'] = [list(map(float, s.split()[1:])) for s in lines]
        if np.shape(info['initial_rotation']) != (len(k), len(k)):
            raise ValueError(f'incomplete rotation in {path}')
    if process == 'isc':
        if int(_keyword(deck, 'trootssl')) != spin:
            raise ValueError(f'wrong triplet component in {path}')
        soc = text.rsplit('Reference SOC (Re and Im):', 1)[1].splitlines()[0]
        info.update(singlet=int(_keyword(deck, 'sroot')), triplet=int(_keyword(deck, 'troot')),
                    ht_step=float(_keyword(deck, 'delq')) if 'doht true' in deck else None,
                    soc=[float(x)*_WN for x in soc.split(',')])
    else:
        lines = text.split('CARTESIAN NON-ADIABATIC COUPLINGS')[-1].split('\n\n')[1]
        cart = [list(map(float, s.split(':')[1].split())) for s in lines.splitlines()]
        nac = [float(s.split()[2])/_WN for s in rows('NACMEs over normal modes (a.u. and cm-1)')]
        info.update(state=int(_keyword(deck, 'iroot')), etf=_keyword(deck, 'etf') == 'true',
                    cartesian_nac=cart, nac=nac)
    return deck, info, number('rate constant is'), int(number('Number of points:'))


def extract(fine, coarse):
    """Check matching decks, Hessians and electronic data before pairing resolutions."""
    cases = {}
    for src in sorted(fine.glob('*_0')):
        name = src.name[:-2]
        process = 'ic' if 'ESD(IC)' in (src/'calc.inp').read_text() else 'isc'
        spins = [1, 0, -1] if process == 'isc' else [0]
        deck = (src/'calc.inp').read_text()
        row = read_hessian(src, deck, 'gs.hess')
        rates, other, couplings = [], [], []
        for m in spins:
            for j, parent in enumerate((fine, coarse)):
                path = parent/f'{name}_{m}'
                inp, info, rate, nt = _read(path, process, m)
                expected = re.sub(r'trootssl \S+', f'trootssl {m}', deck)
                expected = re.sub(r'npoints \d+', f'npoints {nt}', expected)
                if (inp != expected or any((path/f).read_bytes() != (src/f).read_bytes()
                                           for f in ('gs.hess', 'es.hess'))):
                    raise ValueError(f'unmatched input in {path}')
                if process == 'isc':
                    soc = info.pop('soc')
                    if not j:
                        couplings.append(soc)
                    elif couplings[-1] != soc:
                        raise ValueError(f'changed SOC in {path}')
                info['coarse_npoints' if j else 'npoints'] = nt
                if any(row.get(k, v) != v for k, v in info.items()):
                    raise ValueError(f'inconsistent states, modes or gap in {path}')
                row.update(info)
                (other if j else rates).append(rate)
        if row['npoints'] <= row['coarse_npoints']:
            raise ValueError('expected increasing time resolution')
        if couplings:
            row['soc'] = couplings
        if row['surface'] == 'ah':
            row['initial_surface'] = read_hessian(src, deck, 'es.hess')
        row.update(rates=rates, coarse_rates=other)
        cases[name] = row
    if not cases:
        raise ValueError('no ESD controls')
    return dict(version='ORCA 7.0.0', cases=cases)


def excited_final(row):
    return row['process'] == 'isc' and (row['singlet'] != 0 or row['initial'] == 'singlet')


def run(row, *, gpu=False, native=False, measure='ground', spectral_backend='cpu'):
    """Recompute the couplings, gradients and rates with the selected Hessian."""
    if native and excited_final(row):
        raise ValueError('an SCF Hessian cannot replace the excited final surface')
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol, gpu=gpu, level=7)
    options = {k: row[k] for k in ('temperature', 'gamma', 'sigma')}
    if row['surface'] == 'ah':
        other, he, _ = inputs(row['initial_surface'])
        options.update(initial_mol=other, initial_hessian=he, adiabatic_energy=row['adiabatic_cm']/_WN)
    if row['surface'] == 'shift':
        options['e00'] = row['adiabatic_cm']
    if row['process'] == 'ic':
        options.update(state=row['state'], etf=row['etf'])
    else:
        options.update(singlet=row['singlet'], triplet=row['triplet'], initial=row['initial'],
                       ht_step=row['ht_step'])
    return nr.run(mf, row['process'], row['nroots'], tda=row['tda'], mass=mass,
                  hessian=None if native else h, measure=measure, spectral_backend=spectral_backend, **options)


def replay(row, *, spectral_backend='cpu'):
    """Check the nuclear integral with printed modes and constant couplings."""
    if row.get('ht_step'):
        raise ValueError('printed SOC derivatives lack precision, use an electronic calculation')
    options = {k: row[k] for k in ('temperature', 'gamma', 'sigma', 'e00')}
    k = np.array(row['initial_displacement'])
    freq = np.array(row['frequency'][-len(k):])
    if 'initial_surface' in row:
        fi = np.array(row.get('projected_frequency', row['initial_surface']['frequency'][-len(k):]))
        j = np.array(row['initial_rotation'])
        options.update(initial_frequency=fi, duschinsky=np.linalg.inv(j))
        k = np.linalg.solve(j*np.sqrt(fi[:, None]/freq), k)
    options.update(frequency=freq, displacement=-k, measure='ground', backend=spectral_backend)
    if row['process'] == 'ic':
        return nr.ic(nac=row['nac'], **options)
    real, imag = np.array(row['soc']).T
    return nr.isc(soc=real+1j*imag, initial=row['initial'], **options)


def compare(row, result):
    """Keep absolute errors for symmetry zeros and separate time-grid changes."""
    weights = np.asarray(result['weights']) if row['process'] == 'isc' else np.ones(1)
    ref = float(weights @ row['rates'])
    coarse = float(weights @ row['coarse_rates'])
    value = float(result['rate'])
    metrics = dict(reference=ref, rate=value, absolute=abs(value-ref), time_grid=abs(ref-coarse),
                   relative=abs(value/ref-1.) if ref else None,
                   e00=abs(float(result['e00'])-row['e00']))
    if row['process'] == 'isc':
        metrics['components'] = float(np.max(abs(result['sublevel_rates']-row['rates'])))
        z = np.linalg.norm(row['soc'], axis=1)
        metrics['soc'] = float(np.max(abs(abs(result['soc'])-z)))
    elif 'cartesian_nac' in result:
        ref = np.array(row['cartesian_nac'])
        cart = result['cartesian_nac']
        metrics['nac'] = float(min(np.max(abs(cart-ref)), np.max(abs(cart+ref))))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--coarse', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--case', action='append')
    parser.add_argument('--gpu', action='store_true', help='use GPU electronic response')
    parser.add_argument('--spectral-backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--native-hessian', action='store_true')
    parser.add_argument('--measure', choices=('normalized', 'ground'), default='ground')
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.extract:
        if not args.coarse:
            parser.error('--extract requires --coarse')
        write_fixture(args.data, extract(args.extract, args.coarse))
        return
    if args.replay and (args.gpu or args.native_hessian or args.fast_jk or args.measure != 'ground'):
        parser.error('--replay only uses printed data and the ground-coordinate measure')
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    rows = json.loads(args.data.read_text())['cases']
    for name in args.case or rows:
        row = rows[name]
        if args.replay and row.get('ht_step'):
            print(json.dumps(dict(case=name, skipped='rounded SOC derivatives')))
            continue
        if args.native_hessian and excited_final(row):
            print(json.dumps(dict(case=name, skipped='excited final Hessian required')))
            continue
        result = replay(row, spectral_backend=args.spectral_backend) if args.replay else run(
            row, gpu=args.gpu, native=args.native_hessian, measure=args.measure, spectral_backend=args.spectral_backend)
        print(json.dumps(dict(case=name, backend=result.get('backend', 'modes'),
                              spectral_backend=result['spectral_backend'], **compare(row, result))), flush=True)


if __name__ == '__main__':
    main()
