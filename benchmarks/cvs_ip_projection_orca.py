"""Small RHF IP-EOM-CCSD controls with explicit ORCA 7 Ritz histories.

Use --generate DIR --orca /path/to/orca --jobs 4, then --extract DIR.
The model tested against the histories is in benchmarks.cvs_ip_projection.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import cvs_grad_orca as cv

DATA = cv.DATA.with_name('cvs_ip_projection_orca7.json')
# Coordinates in angstroms. The bends have rOH=0.96 and angles 68.20, 68.22
# degrees. Keep the input digits independent of the platform's trig library.
SYSTEMS = {
    'he': ('He 0 0 0', 0, 'cc-pVDZ'),
    'heh': ('He 0 0 0\nH 0 0 0.79', 1, 'cc-pVDZ'),
    'be': ('Be 0 0 0', 0, 'STO-3G'),
    'lih': ('Li 0 0 0\nH 0 0 1.6', 0, 'STO-3G'),
    'h4': ('H 0 0 -1.35\nH 0 0 -.65\nH 0 0 .65\nH 0 0 1.35', 0, 'STO-3G'),
    'h6': ('\n'.join(f'H 0 0 {z:.6f}' for z in (-2.35, -1.65, -.35, .35, 1.65, 2.35)),
           0, 'STO-3G'),
    'beh2': ('H 0 0 -1.3\nBe 0 0 0\nH 0 0 1.3', 0, 'STO-3G'),
    'water_sto': (None, 0, 'STO-3G'),
    'water_631': (None, 0, '6-31G'),
    'water_dz': (None, 0, 'cc-pVDZ'),
    'bend20': ('H 0 -0.538213434780712 0.7949379212375945\nO 0 0 0\n'
               'H 0 0.538213434780712 0.7949379212375945', 0, 'STO-3G'),
    'bend22': ('H 0 -0.5383521694232939 0.7948439731653206\nO 0 0 0\n'
               'H 0 0.5383521694232939 0.7948439731653206', 0, 'STO-3G'),
    'co': ('O 0 0 0\nC 0 0 1.14', 0, 'STO-3G'),
    'h2co': ('O 0 0 0\nC 0 0 1.19\nH .92 0 1.76\nH -.95 0 1.81', 0, 'STO-3G'),
    'ch3f': ('F 0 0 0\nC 0 0 1.38\nH 1.04 .08 1.76\nH -.51 .9 1.67\n'
             'H -.55 -.89 1.71', 0, 'STO-3G'),
    'nh3': ('N 0 0 0\nH 1 0 -.4\nH -.5 .866025403784439 -.4\n'
            'H -.5 -.866025403784439 -.4', 0, 'STO-3G'),
    'ch4': ('C 0 0 0\nH .63 .63 .63\nH .63 -.63 -.63\nH -.63 .63 -.63\n'
            'H -.63 -.63 .63', 0, 'STO-3G'),
}
HOLDOUT = ('co', 'h2co', 'ch3f')
FRAME_PROBES = ('nh3', 'ch4')


def jobs():
    for name in SYSTEMS:
        yield name, 'cvs', 0
        if name in HOLDOUT:
            yield name, 'cvs', 1
        elif not name.startswith('bend'):
            yield name, 'full', 0
    for mode in ('default', 'tight'):
        yield 'water_dz', mode, 0


def key(name, mode, core):
    return f'{name}_{mode}_{core}'


def _input(name, mode, core):
    xyz, charge, basis = SYSTEMS[name]
    s = cv._input('water_full' if mode == 'full' else 'water').replace('cc-pVDZ', basis)
    s = s.replace('CoreOrb[0]=0,0', f'CoreOrb[0]={core},{core}')
    if xyz:
        s = s.split('* xyz')[0] + f'* xyz {charge} 1\n{xyz}\n*\n'
    if mode == 'tight':
        s = s.replace('STol 1e-11', 'STol 1e-12').replace('DTol 1e-8', 'DTol 1e-12')
    options = 'DoLanczos true\n NDav 80' if mode in ('cvs', 'full') else ''
    return s.replace(
        '\n  CheckEachRoot', f'\n {options}\n PrintLevel 3\n  CheckEachRoot'
    )


def _read(out, mode):
    base, total = cv.ref._read(out)
    solver = 'Lanczos' if mode in ('cvs', 'full') else 'Davidson'
    if not re.search(rf'^Solver\s+\.\.\. {solver}', out, re.M) or re.search(r'\bnan\b', out, re.I):
        raise ValueError('unexpected solver or nonfinite ORCA output')
    tol = float(re.search(r'Convergence threshold\s+\.\.\.\s+([.\dE+-]+)', out)[1])
    history = np.array(re.findall(
        r'^IROOT=\s+1:\s+([-\d.]+)\s+[-\d.]+\s+([\d.]+)\s*$', out, re.M), float)
    if (history.ndim != 2 or not np.isfinite(history).all()
            or abs(history[-1, 0] - (total - base)) > 6e-10
            or history[-1, 1] >= tol or np.any(history[:-1, 1] < tol)):
        raise ValueError('incomplete or inconsistent ORCA iteration history')
    return dict(ccsd=base, total=total, threshold=tol,
                omega=history[:, 0].tolist(), residual=history[:, 1].tolist())


def extract(folder):
    data = {}
    for job in jobs():
        tag = key(*job)
        d = folder / tag
        if (d / 'calc.inp').read_text() != _input(*job):
            raise ValueError(f'input changed in {tag}')
        try:
            data[tag] = _read((d / 'calc.out').read_text(), job[1])
        except Exception as exc:
            raise ValueError(f'cannot read {tag}') from exc
    return dict(program='ORCA 7.0.0', cases=data)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generate', type=Path)
    mode.add_argument('--extract', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    a = p.parse_args()
    if a.generate:
        if not a.orca:
            p.error('specify --orca for new calculations')
        cv.ref._run(a.generate, a.orca, a.jobs,
                    points={key(*j): _input(*j) for j in jobs()})
    else:
        print(json.dumps(extract(a.extract), indent=2))
