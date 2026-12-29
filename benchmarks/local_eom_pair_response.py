"""Compare two Lambda domain selectors and a shared external response.

Use two BLAS threads. The archival comparison ignores wall-clock times.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscf
from pyscf import lib

from electrolites import local_eom as le, local_eom_pair as pair
from electrolites import local_eom_pair_dyson as dy, local_eom_pair_response as response
from .local_eom_pair_dyson import ATOM, AUX, BASIS, _dense_lambda, _ground, _max, geometry

DATA = Path(__file__).parent / 'data' / 'local_eom_pair_response.json'


def _evaluate(root, target, projected, external=None, induced=None):
    out = dict(raw=projected.residue.round(11).tolist(),
               raw_error=_max(projected.residue-target.residue),
               raw_mo=_max(projected.ground_mo-target.ground_mo))
    if external is not None:
        bare = projected.ground_mo+external
        total = bare+induced
        for name, mo in (('external', bare), ('response', total)):
            signed = np.sum(mo*projected.charged_mo, axis=1)
            out[name] = signed.round(11).tolist()
            out[name+'_error'] = _max(signed-target.residue)
            out[name+'_mo'] = _max(mo-target.ground_mo)
    return root.space.sector, out


def _estimate(data, dt, roots, targets):
    row = dict(seconds=round(dt, 4), external_norm=_max(data.external_dual_norm),
               induced_norm=_max(data.induced_dual_norm), residual=_max(data.response_residual),
               minimum_gap=_max(data.minimum_gap), matvecs=data.matvecs, warnings=data.warnings)
    for r, t, x in zip(roots, targets, data.shifts):
        sec, values = _evaluate(r, t, x.original, x.external_mo, x.induced_mo)
        np.testing.assert_allclose(values['response'], x.corrected.residue,
                                   rtol=0, atol=1e-10)
        row[sec] = values
    print('external', row, flush=True)
    return row


def study(name):
    n = 1 if name == 'water' else 2
    s = _ground(ATOM if n == 1 else geometry(n), n, limit=1e-5 if n == 1 else None)
    ref = pair.from_dlpno(s)
    cc = _dense_lambda(s).cc
    roots, targets = [], []
    row = dict(e_ref=round(ref.e_reference, 11))
    for sec in ('IP', 'EA'):
        p = pair.Problem(ref, sec, mode='projected')
        space = ref.local_space(sec)
        z = p.solve_local(space, 2, method='davidson', max_space=48, tol=1e-9)
        t = le._dyson(cc, sec, space.expand(z.right), space.expand(z.left))
        roots.append(z)
        targets.append(t)
        row[sec] = dict(energy=z.energies.round(11).tolist(), exact=t.residue.round(11).tolist())
    start = perf_counter()
    initial = response.solve(ref, *roots, mode='projected')
    row['initial'] = _estimate(initial, perf_counter()-start, roots, targets)
    row['initial']['bra_matvecs'] = initial.bra.matvecs
    for key in ('residual', 'amplitude', 'warm'):
        start = perf_counter()
        path = dy.refine_lambda(ref, target=1e-8, max_steps=4, mode='projected', add=3,
                                weight='residual' if key == 'residual' else 'amplitude',
                                coverage=.8, warm_start=key == 'warm')
        details = dict(seconds=round(perf_counter()-start, 4), steps=[], converged=path.converged)
        for bra in path.steps:
            data = dict(size=bra.space.size, cache_bytes=bra.cache_bytes, matvecs=bra.matvecs,
                        projected=_max(bra.projected_residual), full=_max(bra.full_residual))
            data.update([_evaluate(r, t, dy.orbitals(bra, r)) for r, t in zip(roots, targets)])
            details['steps'].append(data)
        row[key] = details
        print(name, key, 'steps', [(x['size'], x['matvecs']) for x in details['steps']],
              'seconds', details['seconds'], flush=True)
        if key == 'warm':
            for x, y in zip(row['amplitude']['steps'], details['steps'], strict=True):
                if x['size'] != y['size']:
                    raise RuntimeError('warm-start trajectory changed dimension')
                for sec in ('IP', 'EA'):
                    np.testing.assert_allclose(x[sec]['raw'], y[sec]['raw'], rtol=0, atol=1e-8)
        else:
            start = perf_counter()
            result = response.estimate(path.steps[-1], *roots, mode='projected')
            details['final'] = _estimate(result, perf_counter()-start, roots, targets)
    return row


def _check(a, b):
    if isinstance(b, dict):
        for k in b.keys()-{'seconds', 'pyscf', 'threads', 'matvecs', 'bra_matvecs'}:
            _check(a[k], b[k])
    elif isinstance(b, list) and b and isinstance(b[0], dict):
        for x, y in zip(a, b, strict=True):
            _check(x, y)
    elif isinstance(b, (int, str)):
        if a != b:
            raise ValueError(f'expected {b}, found {a}')
    else:
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = dict(atom=ATOM, basis=BASIS, aux=AUX, threads=lib.num_threads(),
                  pyscf=pyscf.__version__, water=study('water'), dimer=study('dimer'))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    else:
        _check(result, json.loads(DATA.read_text()))
