"""Localized core windows and excited-state absorption against ORCA 7.0.0."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.xas import build_reference, response
from electrolites import ops, soc_td, xas
from electrolites._population import array_module

CASES = json.loads(Path(__file__).with_name('data').joinpath('transient_orca7.json').read_text())['cases']


def calculate(mf, case, core_fock='orbital'):
    td = response(mf, case)
    initial = case.get('do_trans')
    options = dict(origin=case['origin'], multipoles=True,
                   semiclassical='f_semiclassical' in case.get('transient', {}))
    if case['window'] == [0, -1, -1, -1]:
        no = mf.mol.nelectron//2
        soc_td._dense(td, no, mf.mol.nao-no, True, td.nstates, array_module(mf.mo_coeff), td.conv_tol)
        result = ops.analyze(td, multipoles=False)
        result['transient'] = ops.transient(td, initial, **options)
        return result
    if 'xasloc' in case:
        options.update(xasloc=case['xasloc'], core_fock=core_fock)
    return xas.analyze(td, case['window'], transient=initial, **options)


def _summed(values, labels):
    # A rotation within an exactly degenerate manifold can redistribute
    # intensities. Compare the sum for each pair of manifolds.
    sums = defaultdict(float)
    for key, x in zip(labels, values, strict=True):
        sums[key] += x
    return np.array([sums[key] for key in sorted(sums)])


def deviations(result, ref):
    if 'xasloc' in ref and not np.array_equal(result['core_atoms'], ref['core_atoms']):
        raise ValueError('different core site assignment')
    groups = np.r_[0, np.cumsum(np.diff(ref['energy']) > 1e-8)]
    err = {'energy': float(max(abs(result['energy']-ref['energy'])))}
    if 'xasloc' in ref:
        delta = np.subtract(result['core_population'], ref['core_population'])
        err['core_population'] = float(np.max(abs(delta)))
    for key in ('f_length', 'f_velocity'):
        err[key] = float(max(abs(_summed(result[key], groups)-_summed(ref[key], groups))))
    if 'transient' in ref:
        a, b = result['transient'], ref['transient']
        pairs = [list(zip(t['initial'], t['final'], strict=True)) for t in (a, b)]
        if sorted(pairs[0]) != sorted(pairs[1]):
            raise ValueError('different excited-state transitions')
        labels = [[(groups[i-1], groups[j-1]) for i, j in ps] for ps in pairs]
        idx = {pair: k for k, pair in enumerate(pairs[0])}
        order = [idx[p] for p in pairs[1]]
        for k in b:
            if k.startswith(('f_', 'R_')):
                delta = _summed(a[k], labels[0])-_summed(b[k], labels[1])
            elif k == 'energy':
                delta = a[k][order]-b[k]
            elif k in ('dipole', 'velocity') and len(set(groups)) == len(groups):
                x, y = a[k][order], np.asarray(b[k])
                delta = np.minimum(abs(x-y).max(axis=1), abs(x+y).max(axis=1))
            else:
                continue
            err['transient_'+k] = float(max(abs(delta)))
    return err


def _run(cases, build, solve, compare, names, gpu, level, repeats, projected):
    groups = defaultdict(list)
    for name in names:
        case = cases[name]
        key = case['input'].split('* xyz ')[1], case['xc'], tuple(case.get('atom_grid', ()))
        groups[key].append(name)
    for labels in groups.values():
        start = perf_counter()
        mf = build(cases[labels[0]], gpu, level)
        scf_s = perf_counter()-start
        for name in labels:
            case = cases[name]
            modes = ['orbital', 'projected'] if projected and 'xasloc' in case else ['orbital']
            for mode in modes:
                for rep in range(repeats):
                    start = perf_counter()
                    r = solve(mf, case, mode)
                    seconds = perf_counter()-start
                    r.update(name=name, reference=labels[0], rep=rep, nao=mf.mol.nao,
                             level=case.get('atom_grid', level), scf_s=scf_s,
                             response_s=seconds, errors=compare(r, case))
                    print('RESULT', json.dumps(r, default=lambda v: v.tolist(), allow_nan=False),
                          flush=True)


def run(names, gpu=False, level=5, repeats=1, projected=False):
    _run(CASES, build_reference, calculate, deviations, names, gpu, level, repeats, projected)


def _cli(run, cases, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--projected', action='store_true', help='also run projected Fock windows')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    run(args.names or cases, args.gpu, args.level, args.repeats, args.projected)


if __name__ == '__main__':
    _cli(run, CASES, __doc__)
