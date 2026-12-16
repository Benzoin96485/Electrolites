"""One-photon absorption controls for valence and core transitions, ORCA 7."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.xas import build_reference, response
from electrolites import ops, soc_td, xas
from electrolites._population import array_module

CASES = json.loads(Path(__file__).with_name('data').joinpath('ops_orca7.json').read_text())['cases']


def calculate(mf, case, angular_points=110):
    td = response(mf, case)
    options = dict(origin=case['origin'], multipoles=True, semiclassical=True,
                   angular_points=angular_points)
    if case['window'] == [0, -1, -1, -1]:
        no = mf.mol.nelectron//2
        soc_td._dense(td, no, mf.mol.nao-no, case['tda'], td.nstates,
                      array_module(mf.mo_coeff), td.conv_tol)
        return ops.analyze(td, **options)
    return xas.analyze(td, case['window'], **options)


def deviations(result, ref):
    errors = {}
    for key in ref:
        if key == 'energy' or key.startswith('f_'):
            values = np.asarray(result[key])
            if values.shape != (5,):
                raise ValueError('expected five roots per window')
            errors[key] = float(abs(values-ref[key]).max())
    return errors


def run(names, gpu=False, level=5, repeats=1, angular_points=110):
    groups = {}
    for name in names:
        case = CASES[name]
        key = (case['input'].split('* xyz ')[1], case['xc'])
        groups.setdefault(key, []).append(name)
    for labels in groups.values():
        start = perf_counter()
        mf = build_reference(CASES[labels[0]], gpu, level)
        scf_s = perf_counter()-start
        for name in labels:
            case = CASES[name]
            for rep in range(repeats):
                start = perf_counter()
                r = calculate(mf, case, angular_points)
                seconds = perf_counter()-start
                row = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()}
                row.update(name=name, reference=labels[0], rep=rep, nao=mf.mol.nao, level=level,
                           scf_s=scf_s, response_ops_s=seconds, errors=deviations(r, case))
                print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--angular-points', type=int, default=110)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    run(args.names or CASES, args.gpu, args.level, args.repeats, args.angular_points)
