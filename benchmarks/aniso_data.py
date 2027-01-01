"""TEXP/HEXP controls on one CoH2 electronic calculation.

python -m benchmarks.aniso_data
python -m benchmarks.aniso_data --collect DIR
See docs/M3_ANISO_DATA.md.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from benchmarks.aniso import model, numbers, read_datafile
from benchmarks.aniso_xfie import DATA as XFIE
from electrolites import aniso, qdpt
from electrolites.aniso_data import Measurements, fit

DATA = XFIE.with_name('aniso_data_orca7.json')
CASES = ('positive', 'co', 'both', 'signed', 'tiny', 'zeroT')


def measurements(settings):
    """Only the native syntax used in the paired inputs."""
    def array(key):
        vals = re.search(r'(?im)^\s*' + re.escape(key) + r'\s*=?\s*(.+)$', settings)[1]
        return [float(x) for x in vals.split(',')]

    t, x = array('TEXP_temp'), array('TEXP_chiT')
    tm, b = array('HEXP_temp'), array('HEXP_H')
    m = [array(f'HEXP_M[{i}]') for i in range(len(tm))]
    if len(x) != len(t) or any(len(row) != len(b) for row in m):
        raise ValueError('incomplete input table')
    return np.asarray(t), np.asarray(x), np.asarray(tm), np.asarray(b), np.asarray(m)


def read_table(settings, text, *, driver=True):
    if ((driver and 'ORCA TERMINATED NORMALLY' not in text)
            or not re.search('SINGLE_ANISO ENDED +OK', text)
            or not re.search('included +40 exchange states', text)):
        raise ValueError('expected both completion markers and NCUT 40')
    t, x, tm, b, m = measurements(settings)
    chi = text.split('STATISTICAL |   XT_calc')[1].split('ST.DEV.CHIT')[0]
    rows = [numbers(line)[:7] for line in chi.splitlines() if re.match(r'^ +\| +\d+\.', line)]
    if len(rows) != len(t) or any(len(row) != 7 for row in rows):
        raise ValueError('incomplete susceptibility data')
    temp, calc, observed = np.array(rows).T[[0, 3, 6]]
    if not np.array_equal(observed, x):
        raise ValueError('TEXP observations disagree')
    powder = text.split('HIGH-FIELD POWDER MAGNETIZATION')[1].split('STATISTICAL SUM')[1]
    lines = powder.splitlines()
    if not np.array_equal(numbers(lines[0]), tm):
        raise ValueError('HEXP temperatures disagree')
    rows = [numbers(row) for row in lines[2:2+len(b)]]
    if any(len(row) != 2+len(tm) for row in rows):
        raise ValueError('incomplete magnetization data')
    table = np.array(rows).T
    echoed = text.split('Experimental magnetisation is provided')[1].splitlines()[1:1+len(b)]
    if not np.array_equal(np.array([numbers(row)[1:] for row in echoed]).T, m):
        raise ValueError('HEXP observations disagree')
    rmse_chi = re.search(r'ST.DEV.CHI +: +(\S+)', text)[1]
    deviations = [float(re.search(r'ST.DEV.CHIT: +(\S+)', text)[1]),
                  float(rmse_chi) if rmse_chi != 'Infinity' else rmse_chi,
                  *numbers(re.search(r'ST.DEV.M +(.+)', text)[1])]
    return dict(input=settings, temperature=temp.tolist(), chi_t=calc.tolist(),
                field=table[0].tolist(), moment=table[2:].tolist(), deviations=deviations,
                grid_ignored=[s for s in ['TINT', 'HINT'] if s+' data is ignored' in text])


def collect(root):
    archive, digest = {}, None
    for name in CASES:
        path = root / name
        data = path / 'co.CASSCF.anisofile'
        key = hashlib.sha256(data.read_bytes()).hexdigest()
        if digest is not None and key != digest:
            raise ValueError('unequal electronic data across controls')
        digest = key
        settings = (path / 'co.inp').read_text()
        archive[name] = read_table(settings, (path / 'co.out').read_text())
        standalone = path / 'utility.out'
        if standalone.exists():
            table = read_table(settings, standalone.read_text(), driver=False)
            if table != archive[name]:
                raise ValueError(f'SINGLE_ANISO utility and driver disagree in {name}')
    return dict(sha256=digest, cases=archive), read_datafile(data, 40)


def replay():
    controls = json.loads(DATA.read_text())
    co = json.loads(XFIE.read_text())['co']
    if controls['sha256'] != co['sha256']:
        raise ValueError('mismatched electronic archive')
    return controls, model(co)


def printed_rmse(row):
    """Recompute native statistics using only printed values, preserving units."""
    t, x, tm, b, m = measurements(row['input'])
    r = row['chi_t']-x
    return np.r_[np.sqrt(np.mean(r*r)), np.sqrt(np.mean((r/t)**2)) if np.all(t) else np.inf,
                 np.sqrt(np.mean((row['moment']-m)**2, axis=1))]


def compare(row, system, *, requested=False, order=31):
    """Use the same spins and operators, without fitting a single parameter."""
    t, x, tm, b, m = measurements(row['input'])
    if not requested:
        t, b = row['temperature'], row['field']
    xt = Measurements('chi_t', t, x).compare(system)
    moment = Measurements('moment', tm[:, None], m, field=b).compare(system, order=order)
    return xt, moment


def phi_dimer(path, order):
    """Independent fit of the public PHI exercise 1 tables. No PHI executable."""
    with ZipFile(path) as archive:
        def table(name):
            with archive.open(f'phi_tutorials_and_exercises/ex1_{name}.exp') as stream:
                return np.loadtxt(stream).T
        t, chi = table('sus')
        b, *moments = table('mag')
    data = [Measurements('ratio_t', t, chi, field=.01, sigma=.01),
            Measurements('moment', np.array([2., 4., 8.])[:, None], moments, field=b, sigma=.01)]
    spin, ni_spin = qdpt._spin(.5), qdpt._spin(1.)
    cu = aniso.SpinOrbitModel(np.zeros(2), spin, (2-aniso.GE)*spin)

    def build(p):
        j, d = p
        ni = aniso.SpinOrbitModel.from_hamiltonian(
            d*(ni_spin[2] @ ni_spin[2]), ni_spin, (2-aniso.GE)*ni_spin)
        return aniso.couple([aniso.Center(cu, 2), aniso.Center(ni, 3)], [(0, 1, j)])

    for guess in [[65., 8.], [65., -8.]]:
        result = fit(build, data, guess, order=order)
        print('order', order, 'guess', guess, 'J and D', result.parameters,
              'weighted SSE', result.chi_square,
              'RMSE', np.array([c.rmse() for c in result.comparisons]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--phi', type=Path, metavar='ZIP')
    parser.add_argument('--order', type=int, default=29)
    args = parser.parse_args()
    if args.phi:
        return phi_dimer(args.phi, args.order)
    if args.collect:
        controls, record = collect(args.collect)
        system = model(record)
    else:
        controls, system = replay()
    print('SHA-256 of CoH2 electronic data', controls['sha256'])
    for name, row in controls['cases'].items():
        rmse = np.array(row['deviations'], dtype=float)
        print(name, 'printed ST.DEV [chi*T, chi, M(T1), M(T2)]', rmse)
        np.testing.assert_allclose(printed_rmse(row), rmse, rtol=0, atol=5.1e-9)
        print('requested, printed fields', measurements(row['input'])[3], row['field'])
        if name == 'zeroT':
            print('zero-temperature diagnostic only, first printed T', row['temperature'][0])
            continue
        for request in [False, True]:
            xt, m = compare(row, system, requested=request)
            print('requested' if request else 'printed',
                  'max chi*T relative', np.max(abs(xt.calculated/row['chi_t']-1)),
                  'max M absolute', np.max(abs(m.calculated-row['moment'])),
                  'RMSE', np.r_[xt.rmse(), xt.rmse(chi=True), m.rmse(axis=1)])


if __name__ == '__main__':
    main()
