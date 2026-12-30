"""Full TDHF static Raman and hyperpolarizability from ORCA 7.0.0 field probes."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import td_hessian_orca as ir
from .tda_response_orca import AXES, _matrix

DATA = Path(__file__).with_name('data')/'td_raman_orca7.json'
STEPS = (8, 4, 2, 1)


def inputs(*, reference=ir, steps=STEPS):
    """Include both signs on three axes and three sums in every state."""
    zero = dict(reference.inputs())
    for name in reference.CASES:
        base = zero[name+'-g0']
        yield name+'-g0', base
        for axis in AXES:
            for size in steps:
                for k in (size, -size):
                    f = ','.join(f'{k*.0001:.7f}' if c in axis else '0' for c in 'xyz')
                    field = f' EField {f}\n EFieldOrigin 0,0,0\n'
                    yield f'{name}-{axis}{k}', base.replace('%scf\n', '%scf\n'+field)


def audit(path):
    """Read the signed TDHF pairs, spin, relaxed moments and gradient at each field."""
    return ir.audit(path, jobs=inputs())


def archive():
    return json.loads(DATA.read_text())


def estimates(rows, name, observable='gradient', *, steps=STEPS):
    """All symmetric differences followed by adjacent fourth-order estimates."""
    if observable not in ('gradient', 'dipole'):
        raise ValueError('choose gradient or dipole')
    g0 = np.array(rows[name+'-g0'][observable])
    out = []
    for size in steps:
        p, m = (np.array([rows[f'{name}-{axis}{k}'][observable] for axis in AXES])
                for k in (size, -size))
        values = ((g0-p)+(g0-m))/(size*.0001)**2
        if observable == 'dipole':
            values *= -1
        out.append(np.array([_matrix(v) for v in values.T]))
    return out+[(4*b-a)/3 for a, b in zip(out, out[1:])]


def mixed(name):
    """LiH z-axis derivative from the archived mixed R,F dipole differences."""
    rows = ir.archive()
    out = []
    for h in ir.STEPS:
        value = sum(i*j*rows[f'{name}-f{i*h}-g{j*h}']['dipole'][2]
                    for i in (1, -1) for j in (1, -1))
        out.append(value/(4*h**2*1.e-7))
    return out+[(4*b-a)/3 for a, b in zip(out, out[1:])]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit', type=Path)
    args = cli.parse_args()
    rows = archive()
    if args.audit and audit(args.audit) != rows:
        raise ValueError('archived signed field runs do not match')
    for name in ir.CASES:
        derivatives = estimates(rows, name)
        beta = estimates(rows, name, 'dipole')
        line = dict(case=name, change=float(np.max(abs(derivatives[4]-derivatives[5]))),
                    beta_change=float(np.max(abs(beta[4]-beta[5]))))
        if name.startswith('lih'):
            line.update(axial=float(derivatives[5][5, 2, 2]), mixed=mixed(name)[3])
        print(json.dumps(line))
