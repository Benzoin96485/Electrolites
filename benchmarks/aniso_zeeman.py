"""SINGLE_ANISO cutoff diagnostics for two 40-state Co(II) SOC calculations.

python -m benchmarks.aniso_zeeman
python -m benchmarks.aniso_zeeman --collect DIR
See docs/M3_ANISO_ZEEMAN.md for the assumptions and re-run instructions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso import model, numbers, read_datafile
from benchmarks.aniso_crystal import DATA as CRYSTAL
from benchmarks.aniso_xfie import DATA as XFIE
from electrolites import aniso_data, aniso_zeeman as az

DATA = XFIE.with_name('aniso_zeeman_orca7.json')
DRIVERS = ('default', 'elow', 'emanual', 'n1', 'n2', 'n20', 'n40', 'rhalf',
           'xf_default', 'xf_n2', 'xf_n40', 'xf_rhalf')
ORDERS = {185: 31, 505: 53, 1041: 77, 1981: 107}


def keywords(settings):
    """Standalone keyword records. Use the empirically identified default."""
    options = {}
    for key, line in re.findall(r'^(NCUT|ENCU|ERAT)\s+(.+)$', settings, re.M):
        if key == 'ERAT':
            options['erat'] = float(line)
        elif key == 'NCUT':
            options['ncut'] = int(line)
        else:
            options['encu'] = tuple(map(int, line.split()))
    return options or {'encu': (15, 25)}


def read_table(settings, text, driver=False):
    if (not re.search('SINGLE_ANISO ENDED +OK', text)
            or (driver and 'ORCA TERMINATED NORMALLY' not in text)):
        raise ValueError('incomplete run')
    cut = float(re.search(r'  E = +(\S+) cm\(-1\)', text)[1])
    n = int(re.search(r'Zeeman Hamiltonian included +(\d+)', text)[1])
    lines = text.split('HIGH-FIELD POWDER MAGNETIZATION')[1].split('STATISTICAL SUM')[1].splitlines()
    temp = numbers(lines[0])
    first, last, count = re.search(r'^HINT\s+(.+)', settings, re.M)[1].split()
    fields = np.linspace(float(first), float(last), int(count))
    tm = re.search(r'^TMAG\s+(.+)', settings, re.M)[1].split()
    rows = [numbers(line) for line in lines[2:] if re.match(r'^ +\d+\.\d+\s+\|', line)]
    if (not np.array_equal(temp, np.array(tm[1:], float)) or len(temp) != int(tm[0])
            or len(rows) != len(fields) or any(len(r) != len(temp)+2 for r in rows)
            or not np.allclose(np.array(rows)[:, 0], fields, rtol=0, atol=5.1e-7)):
        raise ValueError('inconsistent temperature or field grid')
    header = int(re.search(r'Zeeman Hamiltonian -+ : +(\d+)', text)[1])
    angular = int(re.search(r'Number of angular grid points -+ : +(\d+)', text)[1])
    approximate = 'contribution of local excited states is computed approximately' in text
    return dict(states=n, header=header, angular=angular, approximate=approximate,
                cutoff_cm=cut, temperature=temp, field=fields.tolist(),
                moment=np.array(rows).T[2:].tolist())


def collect(root):
    native = root / 'native'
    co, cl = [native / f'{stem}.CASSCF.anisofile' for stem in ('co', 'cobalt')]
    archive = dict(sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in [co, cl]],
                   cobalt=read_datafile(cl, 40), cases={})
    for source in sorted(native.glob('*.in')):
        name, settings = source.stem, source.read_text()
        electronic = re.search(r'^DATA\s+(\S+)', settings, re.M)[1]
        if electronic != (cl if name.startswith('cl_') else co).name:
            raise ValueError('unexpected electronic input')
        table = read_table(settings, (native / f'{name}.out').read_text())
        if name in DRIVERS:
            path = root / name
            if (path / co.name).read_bytes() != co.read_bytes():
                raise ValueError('different SOC data across driver runs')
            if table != read_table(settings, (path / 'co.out').read_text(), driver=True):
                raise ValueError(f'driver and standalone disagree for {name}')
            table['driver_input'] = (path / 'co.inp').read_text()
        archive['cases'][name] = dict(input=settings, **table)
    expected = set(json.loads(DATA.read_text())['cases'])
    if set(archive['cases']) != expected:
        raise ValueError('missing or extra standalone controls')
    return archive, read_datafile(co, 40)


def replay():
    archive = json.loads(DATA.read_text())
    co = json.loads(XFIE.read_text())['co']
    cl = json.loads(CRYSTAL.read_text())['CoCl4(2-)']
    if archive['sha256'] != [co['sha256'], cl['sha256']]:
        raise ValueError('mismatched electronic data')
    return archive, co


def compare(archive, co, order=None):
    """Compare at the same retained count and on paired full-space grids."""
    systems = [model(co), model(archive['cobalt'])]
    exact, scans = {}, {}
    for name, row in archive['cases'].items():
        species = int(name.startswith('cl_'))
        m = systems[species]
        temp, fields = row['temperature'], row['field']
        t, b = np.array(temp)[:, None], np.array(fields)
        angular = order if order is not None else ORDERS[row['angular']]
        grid = (species, tuple(temp), tuple(fields), angular)
        options = keywords(row['input'])
        selected = az.select(m, t, b, **options)
        if selected.requested != row['header']:
            raise ValueError(f'unexpected header count in {name}')
        if row['header'] != row['states']:
            if 'XFIE' not in row['input']:
                raise ValueError(f'unexpected change of count in {name}')
            print(name, 'XFIE count change', row['header'], row['states'])
            options = dict(ncut=row['states'])
            selected = az.select(m, t, b, **options)
        if selected.requested != row['states']:
            raise ValueError(f'unexpected number of states in {name}')
        if selected.expanded:
            print(name, 'cut inside multiplet, native count', row['states'],
                  'completed count', selected.states)
            continue
        if grid not in exact:
            exact[grid] = aniso_data.magnetization(m, t, b, order=angular)
        key = grid+(selected.states,)
        if key not in scans:
            scans[key] = az.magnetization(m, t, b, order=angular, **options)
        result = scans[key]
        full = exact[grid]
        estimates = np.array([result.projected_mu_b, result.virtual_mu_b, result.moment_mu_b])
        delta = np.max(abs(estimates-full), axis=(1, 2))
        valid = np.isfinite(result.virtual_mu_b)
        if not valid.any():
            raise ValueError(f'no separated orientations in {name}')
        error = np.max(abs(result.virtual_mu_b[valid]-np.asarray(row['moment'])[valid]))
        print(f'{name:12s} {selected.states:2d}  cutoff delta {selected.cutoff_cm-row["cutoff_cm"]:+.2e}',
              f'gap {result.min_gap_cm.min():8.2f} high weight {result.omitted_population.max():.2e}',
              f'native delta {error:.2e} ({valid.sum()}/{valid.size})',
              'projected, virtual and thermal vs full', delta)
        yield name, error, delta, result, full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--order', type=int, help='override per-case Lebedev order')
    args = parser.parse_args()
    archive, co = collect(args.collect) if args.collect else replay()
    errors = [error for _, error, *_ in compare(archive, co, order=args.order)]
    print('Comparisons excluding multiplet splits', len(errors), 'maximum native delta', max(errors))


if __name__ == '__main__':
    main()
