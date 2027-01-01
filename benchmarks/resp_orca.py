"""Restrained atomic charges, reference charges and ORCA 7 iteration checks."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.chelpg_orca import SYSTEMS, native, recipe, reference
from electrolites import chelpg, resp

DATA = Path(__file__).with_name('data')/'resp_orca7.json'


def cases():
    for name in ('water', 'acetate', 'hi', 'nh2', 'lif', 'h2co'):
        n = len(SYSTEMS[name][0].split('; '))
        w = [.003+i*.002 for i in range(n)]
        r = [.1-.03*i for i in range(n)]
        for k, extra, kw in (
                ('d', '', {}),
                ('q', 'resppenalty quadratic', dict(penalty='quadratic')),
                ('h', 'respwa .01 respwb .002', dict(weights=.01, width=.002)),
                ('a', 'respwa .01', dict(weights=.01)),
                ('k', 'respwa 1.0', dict(weights=1.)),
                ('b', 'respwb .5', dict(width=.5)),
                ('ref', 'respwfile "wa.xyz" respqreffile "qq.xyz"', dict(weights=w, reference=r)),
                ('rq', 'respwfile "wa.xyz" respqreffile "qq.xyz" resppenalty quadratic',
                 dict(weights=w, reference=r, penalty='quadratic')),
                ('w', 'respwfile "wa.xyz"', dict(weights=w)),
                ('r', 'respqreffile "qq.xyz"', dict(reference=r)),
                ('z', 'respwa 0.', dict(weights=0.)),
                ('qd', 'resppenalty quadratic dipole true', dict(penalty='quadratic', dipole=True))):
            files = {'calc.inp': recipe(name, {}, method='RESP', extra=extra)}
            for filename, values in (('wa.xyz', w), ('qq.xyz', r)):
                if filename in extra:
                    files[filename] = f'{n}\nGenerated\n'+'\n'.join(map(str, values))+'\n'
            yield name+'-'+k, name, kw, files


def extract(path, files):
    if any((path/f).read_text() != text for f, text in files.items()):
        raise ValueError('native inputs changed')
    out = (path/'calc.out').read_text()
    if ('Program Version 7.0.0' not in out or 'RESP CHARGES GENERATION' not in out
            or 'SCF CONVERGED AFTER' not in out):
        raise ValueError('wrong native version or missing SCF')
    code = int((path/'status').read_text())
    if code:
        if ('Error in LINEQ_Gauss_Jordan' not in out or 'ORCA TERMINATED NORMALLY' in out
                or 'RESP Charges ' in out or not (path/'calc.vpot').exists()):
            raise ValueError(f'unexpected ORCA failure in {path}')
        return dict(status=code, failure='LINEQ_Gauss_Jordan')
    field, q = native(path, files['calc.inp'])
    steps = []
    if 'Iter     dqmax' in out:
        steps = [float(x) for x in re.findall(r'(?m)^ *\d+ +([0-9.]+) *$',
                 out.split('Iter     dqmax')[1].split('Charges calculated')[0])]
    return dict(status=0, count=len(field), charges=q.tolist(), dqmax=steps)


def fixed_point(coords, base, kw, count):
    """Independent dense KKT iteration on the exact computed potential.

    The first iteration uses the quadratic penalty, then the hyperbolic
    diagonal is evaluated at the previous iterate.
    """
    k = 1./np.linalg.norm(base['grid'][:, None]-coords, axis=2)
    a = np.block([[k.T @ k, np.ones((len(coords), 1))],
                  [np.ones((1, len(coords))), np.zeros((1, 1))]])
    b = np.r_[k.T @ base['potential'], base['total_charge']]
    weights = np.broadcast_to(kw.get('weights', .0005), len(coords))
    ref = np.asarray(kw.get('reference', 0.))
    width = kw.get('width', .1)
    q = np.zeros(len(coords))
    diff = []
    for cycle in range(count):
        w = weights/np.hypot(q-ref, width) if cycle else weights
        x = np.linalg.solve(a+np.diag(np.r_[w, 0.]), b+np.r_[w*ref, 0.])[:-1]
        diff.append(float(abs(x-q).max()))
        q = x
    return q, diff


def compare(state, tag, opt, record):
    result = resp.kernel(state, **opt, return_grid=True)
    values = dict(tag=tag, status=record['status'], gpu=result['backend'] == 'gpu',
                  iterations=result['iterations'], gradient=result['gradient_norm'],
                  constraints=result['constraint_error'])
    if record['status']:
        if tag != 'lif-qd' or record.get('failure') != 'LINEQ_Gauss_Jordan':
            raise ValueError(f'unexpected native failure for {tag}')
        direct = chelpg.kernel(state, dipole=True)
        values.update(unique=result['nfree'] == 0, reproduced=float(
            abs(direct['charges']-result['charges']).max()), prediction=result['charges'].tolist())
        return values
    if record['count'] != result['npoints']:
        raise ValueError('different ESP grid sizes')
    q = np.asarray(record['charges'])
    values['error'] = float(abs(result['charges']-q).max())
    if record['dqmax'] and not opt.get('dipole'):
        y, changes = fixed_point(state.mol.atom_coords(), result, opt, len(record['dqmax']))
        values.update(replay=float(abs(y-q).max()),
                      trajectory=float(np.max(np.abs(np.array(changes)-record['dqmax']))),
                      last=record['dqmax'][-1])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.save and not args.read:
        parser.error('--save requires --read')
    data = {} if args.read or args.write else json.loads(DATA.read_text())
    states = {}
    for tag, system, opt, files in cases():
        if args.write:
            path = args.write/tag
            path.mkdir(parents=True)
            for file, content in files.items():
                (path/file).write_text(content)
            continue
        if args.read:
            data[tag] = extract(args.read/tag, files)
        if system not in states:
            states[system] = reference(system, args.gpu)
        print(json.dumps(compare(states[system], tag, opt, data[tag]), allow_nan=False), flush=True)
    if args.save:
        args.save.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
