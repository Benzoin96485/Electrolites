"""RHF fixed-T pair Lambda, reduced Dyson amplitudes and external checks.

Use two BLAS threads. See docs/M3_LOCAL_EOM_PAIR_DYSON.md for limitations.
"""
import argparse
from pathlib import Path
import gc
import json
from time import perf_counter
import tracemalloc

import numpy as np
import pyscf
from pyscf import lib

from electrolites import local_eom as le, local_eom_pair as pair
from electrolites import local_eom_pair_dyson as dy
from .local_eom import ATOM, AUX
from .local_eom_pair import _ground, _max
from .local_eom_ri import BASIS, geometry

DATA = Path(__file__).parent / 'data' / 'local_eom_pair_dyson.json'
WATER = DATA.with_name('local_eom_orca7.json')
CASES = ('water', 'limit', 'dimer')


def _measure(function, *args, **options):
    gc.collect()
    tracemalloc.start()
    try:
        start = perf_counter()
        result = function(*args, **options)
        stats = dict(seconds=round(perf_counter()-start, 4),
                     peak_bytes=tracemalloc.get_traced_memory()[1])
        return result, stats
    finally:
        tracemalloc.stop()


def _dense_lambda(solver):
    dense = le.back_transform(solver)
    dense.cc.conv_tol_normt = 1e-11
    le._lambda(dense.cc, False)
    return dense


def _amplitudes(bra):
    return dict(size=bra.space.size, bytes=bra.lam.nbytes, cache_bytes=bra.cache_bytes,
                projected=_max(bra.projected_residual), full=_max(bra.full_residual))


def _state(reference, roots, path, dense):
    sector, space = roots.space.sector, roots.space
    right, left = space.expand(roots.right), space.expand(roots.left)
    exact = le._dyson(dense.cc, sector, right, left)
    out = dict(energy=roots.energies.round(11).tolist(), size=space.size,
               full=space.full_size, projected_residual=_max(roots.projected_residual),
               full_residual=_max(roots.full_residual),
               exact_residue=exact.residue.round(11).tolist(), steps=[])
    for k, bra in enumerate(path.steps):
        d, stats = _measure(dy.orbitals, bra, roots)
        data = dict(residue=d.residue.round(11).tolist(),
                    residue_error=_max(d.residue-exact.residue),
                    pole_error=_max(d.pole_strength-exact.pole_strength),
                    charged_mo_error=_max(d.charged_mo-exact.charged_mo),
                    ground_mo_error=_max(d.ground_mo-exact.ground_mo), **stats)
        print(sector, k, data, flush=True)
        out['steps'].append(data)
    if max(s['charged_mo_error'] for s in out['steps']) > 1e-10:
        raise RuntimeError('charged-bra discrepancy at fixed charged vectors')
    if path.converged and max(data['residue_error'], data['ground_mo_error']) > 1e-8:
        raise RuntimeError('failed to recover the full fixed-T Lambda limit')
    if reference.cc.t2 is not None or reference.cc.l2 is not None:
        raise RuntimeError('pair solver populated global amplitudes')
    return out, d


def case(name):
    """Freeze the charged roots and T while changing the Lambda space."""
    count = 2 if name == 'dimer' else 1
    cut = dict(dimer=None, water=1e-5, limit=0.)[name]
    solver = _ground(ATOM if count == 1 else geometry(count), count, limit=cut)
    ref = pair.from_dlpno(solver)
    n, v = ref.singles.shape
    total = n*v+(n*v)*(n*v+1)//2
    print(name, 'full size', total, flush=True)
    dense, dense_stats = _measure(_dense_lambda, solver)
    print(name, 'dense', dense_stats, flush=True)
    # Direct uses no retained ladder cache. Compare at the first step.
    direct, stats = _measure(dy.solve_lambda, ref, tol=1e-9)
    print(name, 'direct', _amplitudes(direct), stats, flush=True)
    settings = (dict(add=2, max_steps=2, coverage=.9) if count > 1
                else dict(add=4, max_steps=7))
    path = dy.refine_lambda(ref, mode='projected', target=1e-8, tol=1e-9, **settings)
    err = _max(path.steps[0].lam-direct.lam)
    if err > 1e-9 or (count == 1 and not path.converged):
        raise RuntimeError('Lambda validation failed')
    out = dict(nocc=n, nvir=v, t_bytes=ref.amplitude_bytes, frame_bytes=ref.frame_bytes,
               t_singles_residual=_max(direct.singles_residual),
               full_size=total, full_l_bytes=dense.cc.l1.nbytes+dense.cc.l2.nbytes,
               e_ref=round(ref.e_reference, 11), strong=int(ref.strong.sum()),
               direct=stats, dense=dense_stats, direct_error=err,
               converged=path.converged, steps=[_amplitudes(x) for x in path.steps])
    print(name, out, flush=True)
    vectors = {}
    for sector in ('IP', 'EA'):
        p = pair.Problem(ref, sector, mode='projected')
        s = ref.local_space(sector)
        roots = p.solve_local(s, 2, method='davidson', tol=1e-9, max_space=48, check_full=True)
        out[sector], vectors[sector] = _state(ref, roots, path, dense)
        if name == 'limit':
            control = json.loads(WATER.read_text())['electrolites'][sector]
            out[sector]['ccsd_residue_error'] = _max(vectors[sector].residue-control['residue'][:2])
            if out[sector]['ccsd_residue_error'] > 1e-7:
                raise RuntimeError('canonical residue mismatch')
    return out, vectors


def _check(current, stored):
    if isinstance(stored, dict):
        if current.keys() != stored.keys():
            raise ValueError('archive keys changed')
        for key in current.keys()-{'seconds', 'peak_bytes', 'threads', 'pyscf'}:
            _check(current[key], stored[key])
    elif isinstance(stored, list) and stored and isinstance(stored[0], dict):
        for a, b in zip(current, stored, strict=True):
            _check(a, b)
    elif isinstance(stored, (str, int)):
        if current != stored:
            raise ValueError(f'expected {stored}, found {current}')
    else:
        np.testing.assert_allclose(current, stored, atol=1e-8, rtol=1e-5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    output = dict(pyscf=pyscf.__version__, threads=lib.num_threads(), atom=ATOM,
                  basis=BASIS, aux=AUX, cases={name: case(name)[0] for name in CASES})
    if args.out:
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    else:
        _check(output, json.loads(DATA.read_text()))
