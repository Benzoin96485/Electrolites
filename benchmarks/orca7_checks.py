"""Recheck earlier ORCA 7 observations using only the saved ORCA data."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name('data')


def _load(name):
    return json.loads((DATA/f'{name}_orca7.json').read_text())


def _permutation(t):
    a = np.asarray(t)
    return max(float(np.max(abs(a-a.swapaxes(0, axis)))) for axis in (1, 2))


def checks():
    """Return values for the controls discussed in docs/ORCA7_DISCREPANCIES.md."""
    h2s = _load('triplet')['h2s_rhf_rpa_fd']
    gradient = {}
    for key in ('S_y', 'H1_y'):
        row = h2s[key]
        energy = dict(zip(h2s['offsets'], row['energies']))
        gradient[key] = dict(analytic=row['gradient'])
        for m in (1, 2):
            step = m*h2s['step']
            gradient[key][str(step)] = (energy[m]-energy[-m])/(2*step)

    beta = {}
    for key, row in _load('hyperpolar')['cases'].items():
        if 'beta_fd' in row:
            beta[key] = {which: dict(zzz=row[which][2][2][2], permutation=_permutation(row[which]))
                         for which in ('beta', 'beta_fd')}

    origins = {}
    ops = _load('ops')['cases']
    for loc, suffix in (('zero', '-zero'), ('mass', ''), ('charge', '-charge'), ('shift', '-shift')):
        row = ops['water-o-rhf-tda'+suffix]
        origins[loc] = {name: row[name][2] for name in ('energy', 'f_velocity', 'f_second_velocity')}

    transient = {}
    uxas = _load('uxas')['cases']
    for name, pair in (('nh2-uhf', (2, 4)), ('ch2-uhf', (3, 5)), ('hco-pbe0', (2, 3)),
                       ('peroxide-uhf', (2, 3))):
        for index in (0, 1):
            row = uxas[f'{name}-tda-origin{index}']['transient']
            pos = list(zip(row['initial'], row['final'])).index(pair)
            transient.setdefault(name, []).append({key: row[key][pos] for key in
                                                    ('energy', 'f_length', 'f_velocity', 'f_semiclassical')})

    dyson = {}
    for key, row in _load('ueom_dyson').items():
        dyson[key] = dict(printed=row['main'], exported=np.abs(row['raw_mo']).argmax(axis=1).tolist())
    translations = _load('vibronic')['cases']['h2-ht']['translations']
    groups = Counter((np.sign(r['dipole_z']*r['derivative_z']), r['rate']) for r in translations)
    h2 = [dict(relative_sign=int(sign), rate=rate, count=num) for (sign, rate), num in groups.items()]
    return dict(h2s_gradient=gradient, static_beta=beta, oxygen_edge=origins,
                transient=transient, dyson=dyson, h2_translations=h2)


if __name__ == '__main__':
    print(json.dumps(checks(), indent=2, allow_nan=False))
