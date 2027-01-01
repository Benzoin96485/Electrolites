"""Replay field-resolved native SINGLE_ANISO tables. See M3_ANISO_ZEEM_SPECTRUM.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso_zeeman import DATA as CUT, model, replay
from electrolites.aniso_zeem import spectrum

DATA = CUT.with_name('aniso_zeem_orca7.json')
COUNTS = dict(unit=3, scaled=3, cut=3, zero=2, fixed=6, cobalt=3)


def _success(directory, stem):
    text = (directory / f'{stem}.out').read_text()
    if ((directory / f'{stem}.status').read_text().strip() != '0'
            or 'SINGLE_ANISO ENDED  OK' not in text
            or (stem == 'co' and 'ORCA TERMINATED NORMALLY' not in text)):
        raise ValueError(f'incomplete {directory}')
    return int(re.search(r'Zeeman Hamiltonian included +(\d+)', text)[1])


def collect(root):
    """Require complete runs and byte-identical driver and standalone tables."""
    manual = (root / 'manual/co.inp').read_text()
    fixed = (root / 'fixed/co.inp').read_text()
    if (fixed.replace(']= ', '] ') != manual or fixed.count(']= ') != 6
            or (root / 'manual/co.status').read_text().strip() != '3'
            or 'Invalid assignment in CASSCF::ANISO' not in (root / 'manual/co.err').read_text()):
        raise ValueError('invalid syntax control')
    prior, _ = replay()
    result = dict(sha256=prior['sha256'], manual=manual, cases={})
    for name, count in COUNTS.items():
        cobalt = name == 'cobalt'
        path = root / 'native' / name
        n = _success(path, 'utility')
        data = next(path.glob('*.anisofile'))
        if hashlib.sha256(data.read_bytes()).hexdigest() != prior['sha256'][int(cobalt)]:
            raise ValueError('unexpected electronic structure')
        text = (path / 'co.anisoinp').read_text()
        if not cobalt:
            if (_success(root / name, 'co') != n or (root / name / 'co.anisoinp').read_text() != text
                    or (root / name / data.name).read_bytes() != data.read_bytes()):
                raise ValueError(f'inconsistent runs for {name}')
        start, end, number = re.search(r'^HINT\s+(.+)', text, re.M)[1].split()
        grid = np.linspace(float(start), float(end), int(number))
        grid[grid == 0.] = 1.e-4
        lines = text.split('\nZEEM\n')[1].splitlines()
        dirs = np.array([line.split() for line in lines[1:count+1]], float)
        if int(lines[0]) != count or len(list(path.glob('zeeman_energy_*.dat'))) != count:
            raise ValueError('inconsistent number of files')
        tables = []
        for j, direction in enumerate(dirs, 1):
            f = path / f'zeeman_energy_{j:03d}.dat'
            if not cobalt and f.read_bytes() != (root / name / f.name).read_bytes():
                raise ValueError(f'unmatched table {name} {j}')
            actual = np.array(f.read_text().splitlines()[0].split(':')[1].split(), float)
            np.testing.assert_allclose(actual, direction/np.linalg.norm(direction), atol=1.e-14, rtol=0)
            table = np.loadtxt(f, ndmin=2)
            if (table.shape != (len(grid), n+1) or not np.isfinite(table).all()
                    or (np.diff(table[:, 1:], axis=1) < 0).any()):
                raise ValueError(f'invalid table {name} {j}')
            np.testing.assert_allclose(table[:, 0], grid, atol=1.e-9, rtol=0)
            tables.append(table[:, 1:].tolist())
        result['cases'][name] = dict(input=None if cobalt else (root / name / 'co.inp').read_text(),
                                     standalone=text, fields=grid.tolist(), ncut=n,
                                     directions=dirs.tolist(), energies=tables)
    return result


def compare(records):
    archive, co = replay()
    if records['sha256'] != archive['sha256']:
        raise ValueError('unexpected archive')
    systems = [model(co), model(archive['cobalt'])]
    for name, row in records['cases'].items():
        m = systems[int(name == 'cobalt')]
        error, shifts, unresolved, inserted = 0., 0., 0, 0
        for n, energies in zip(row['directions'], row['energies'], strict=True):
            result = spectrum(m, row['fields'], n, ncut=row['ncut'])
            diff = result.energies_cm - energies
            error = max(error, abs(diff).max())
            shifts = max(shifts, abs(diff-diff[0]).max())
            unresolved += (~result.resolved).sum()
            inserted += result.refinements
        yield name, np.size(row['energies']), error, shifts, unresolved, inserted


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collect', type=Path)
    args = ap.parse_args()
    if args.collect:
        saved = collect(args.collect)
        DATA.write_text(json.dumps(saved, separators=(',', ':'), allow_nan=False)+'\n')
    print('case     values max|E|   max|delta| (cm^-1 errors) unresolved inserted')
    for case, size, err, delta, bad, count in compare(json.loads(DATA.read_text())):
        print(f'{case:8} {size:4} {err:.5e} {delta:.5e} {bad:4} {count:4}')
