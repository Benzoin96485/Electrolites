"""Rotated LiF dipole constraints and native failure modes."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.chelpg_orca import BOHR, neutral_constraints, reference
from electrolites import resp

DATA = Path(__file__).with_name('data')/'resp_linear.json'


def decks():
    axis = np.array([.1, .17, 1.543])
    length = np.linalg.norm(axis)
    for name, vec in [('tilt', axis), ('axial', [0., 0., length]),
                      ('plane', [length*.6, 0., length*.8]),
                      ('oblique', [length/3, -length*2/3, length*2/3])]:
        for shift in (False, True):
            start = np.array([.371, -.52, .314]) if shift else np.zeros(3)
            xyz = '\n'.join(f'{s} '+' '.join(f'{x:.15g}' for x in p)
                            for s, p in zip(('Li', 'F'), (start, start+vec)))
            for method, key, extra in [('chelpg', 'CHELPG', ''),
                                       ('quadratic', 'RESP', 'resppenalty quadratic'),
                                       ('hyperbolic', 'RESP', '')]:
                for enabled in (False, True):
                    tag = f'{name}-{int(shift)}-{method}-{int(enabled)}'
                    yield tag, f"""! RHF def2-SVP ExtremeSCF NoRI NoCOSX NoSym NoAutoStart {key}
%chelpg dipole {enabled} {extra} end
*xyz 0 1
{xyz}
*
"""


def collect(path, deck):
    t = (path/'calc.out').read_text()
    status = int((path/'status').read_text())
    if ((path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in t
            or 'SCF CONVERGED AFTER' not in t or not (path/'calc.vpot').exists()):
        raise ValueError('incomplete native LiF control')
    energy = float(re.findall(r'Total Energy\s+:\s+([-0-9.]+) Eh', t)[-1])
    if status:
        if ('Error in LINEQ_Gauss_Jordan' not in t or
                'ORCA TERMINATED NORMALLY' in t or 'error termination in LEANSCF' not in t):
            raise ValueError(f'unrecognized failure {path}')
        return dict(status=status, energy=energy)
    if 'ORCA TERMINATED NORMALLY' not in t:
        raise ValueError('missing normal termination')
    text = (path/'calc.property.txt').read_text()
    lines = text.split('$SCF_CHELPG_Population_Analysis\n')[1].split('&AtomicCharges ')[1]
    q = np.array([float(s.split()[1]) for s in lines.splitlines()[3:5]])
    return dict(status=0, energy=energy, charges=q.tolist(), **neutral_constraints(path, q))


def summary(data):
    mf = reference('lif')
    a = resp.kernel(mf, dipole=True, penalty='quadratic')
    bond = mf.mol.atom_coords()[1]-mf.mol.atom_coords()[0]
    projected = -(bond @ a['target_dipole'])/(bond @ bond)
    np.testing.assert_allclose(a['charges'], [projected, -projected], atol=1.e-12, rtol=0)
    assert a['nfree'] == 0
    print('length, projection, energy', np.linalg.norm(bond)*BOHR, projected, mf.e_tot)
    for method in ('chelpg', 'quadratic', 'hyperbolic'):
        for enabled in (False, True):
            rows = {k: d for k, d in data.items() if k.endswith(f'-{method}-{int(enabled)}')}
            assert len(rows) == 8
            failures = [k for k, d in rows.items() if d['status']]
            ok = [d for d in rows.values() if not d['status']]
            err = max((abs(d['charges'][0]-projected) for d in ok), default=None)
            print(method, enabled, 'failed', len(failures), failures, 'max deviation', err)
    print('energy spread', np.ptp([d['energy'] for d in data.values()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if args.write:
        for tag, deck in decks():
            path = args.write/tag
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(deck)
        return
    if args.read:
        data = {tag: collect(args.read/tag, deck) for tag, deck in decks()}
    else:
        data = json.loads(DATA.read_text())
    summary(data)
    if args.save:
        args.save.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
