"""RHF pair EE-EOM-CCSD, fixed-amplitude controls and measured storage.

Run with three CPU threads. The numerical comparison uses the water and
ORCA 7 controls of benchmarks.local_steom. No external programs are run.
"""
import argparse
import gc
import json
from pathlib import Path
import re
from time import perf_counter
import tracemalloc

import numpy as np
import pyscf
from pyscf import gto, lib, scf

from electrolites import local_eom_pair as pair, local_ee_pair as ee
from .local_eom_pair import _ground, _max
from .local_eom_ri import BASIS, geometry
from .local_steom import ATOM, AUX, DATA as ORCA, values
from .local_steom_pair import _reference


DATA = Path(__file__).parent / 'data' / 'local_ee_pair.json'


def _record(x):
    out = dict(size=x.space.size, full=x.space.full_size, energy=values(x.energies),
               singles=values(x.singles_weight), residual=_max(x.projected_residual))
    if x.full_residual is not None:
        out['omitted_and_retained'] = _max(x.full_residual)
    if x.absorption is not None:
        a = x.absorption
        out.update(f=values(a.f), z1=a.singles_residual, lam=a.lambda_residual)
    return out


def water():
    original = json.loads(ORCA.read_text())
    meta = original['meta']
    if (meta['atom'], meta['basis'], meta['aux'], meta['orca']) != (ATOM, BASIS, AUX, '7.0.0'):
        raise ValueError('different water controls')
    mf = scf.RHF(gto.M(atom=ATOM, basis=BASIS, verbose=0)).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    out = {}
    for core, cut in [(True, x) for x in (1e-5, 1e-6, 1e-7, 0.)]+[(False, 0.)]:
        ref = _reference(mf, cut, core)
        suffix = '' if core else 'all'
        tag = f'{cut:g}' if cut else suffix
        control = original['host']['EE'+tag]
        if abs(ref.e_reference-control['e_reference']) > 1e-8:
            raise RuntimeError('water reference energy check failed')
        for spin in ('S', 'T'):
            p = ee.Problem(ref, triplet=spin == 'T', mode='projected')
            opts = dict(left=True, tol=1e-9, properties='fixed_t' if spin == 'S' else False)
            full = p.solve(p.full_space(), 4, check_full=True, **opts)
            error = _max(full.energies-control[spin])
            if spin == 'S':
                error = max(error, _max(full.singles_weight-control['weights']),
                            _max(full.absorption.f-control['f']),
                            abs(full.absorption.singles_residual-control['z1']))
            if error > 1e-7:
                raise RuntimeError(f'expanded fixed-T comparison failed at {tag} {spin}')
            row = dict(reference=round(ref.e_reference, 11), full=_record(full), error=error)
            if cut:
                if cut == 1e-5:
                    path = p.refine(p.local_space(), 4, target=.002, add=3, max_steps=6, **opts)
                    if not path.converged:
                        raise RuntimeError('residual enrichment failed')
                    local = path.steps[0]
                    row['path'] = [_record(t) for t in path.steps]
                else:
                    local = p.solve(p.local_space(), 4, check_full=True, **opts)
                row['local'] = _record(local)
                row['local_error'] = _max(local.energies-full.energies)
            elif spin == 'S':
                for label in ('EE4', 'RI4'):
                    ext = original['external'][label+suffix]
                    row[label+suffix] = dict(energy=_max(full.energies-ext['S']),
                                             f=_max(full.absorption.f-ext['f']))
            name = 'EE'+tag+'_'+spin
            print(name, 'size', full.space.size, 'fixed T', error, 'local',
                  row.get('local_error'), flush=True)
            out[name] = row
    return out


def _measure(ref, triplet, mode):
    gc.collect()
    tracemalloc.start()
    try:
        start = perf_counter()
        p = ee.Problem(ref, triplet=triplet, mode=mode)
        sp = p.local_space()
        p.prepare(sp)
        prep = perf_counter()-start
        keep = tracemalloc.get_traced_memory()[0]
        x = np.random.default_rng(1759).normal(size=(2, sp.size))
        y = np.stack([p.action(sp, x, left=k) for k in (False, True)])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    start = perf_counter()
    for left in (False, True):
        p.action(sp, x, left=left)
    elapsed = perf_counter()-start
    m = dict(prepare_s=round(prep, 5), retained=keep, peak=peak,
             action_s=round(elapsed, 6), links=p.cache_bytes)
    return p, sp, y, m


def cluster(n):
    ref = pair.from_dlpno(_ground(geometry(n), n), missing='zero')
    o, v = ref.singles.shape
    result = dict(occupied=o, virtual=v, strong=int(ref.strong.sum()),
                  pair_coefficients=ref.amplitude_bytes, frames=ref.frame_bytes,
                  dense_coefficients=8*(o*v+o*o*v*v))
    for spin in ('S', 'T'):
        p, sp, control, d = _measure(ref, spin == 'T', 'direct')
        del p, sp
        p, sp, y, a = _measure(ref, spin == 'T', 'projected')
        error = _max(y-control)
        if error > 1e-9:
            raise RuntimeError('direct and projected EE action discrepancy')
        start = perf_counter()
        roots = p.solve(sp, 3, tol=1e-8)
        elapsed = perf_counter()-start
        out = _record(roots)
        out.update(direct=d, projected=a, action_error=error, solve_s=round(elapsed, 4))
        result[spin] = out
        print(n, spin, out, flush=True)
        del p, sp
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--section', choices=['water', 'clusters'])
    args = parser.parse_args()
    actual = dict(pyscf=pyscf.__version__, threads=lib.num_threads(), basis=BASIS, aux=AUX)
    if args.section != 'clusters':
        actual['water'] = water()
    if args.section != 'water':
        actual['clusters'] = {str(n): cluster(n) for n in range(1, 5)}
    if args.out:
        raw = json.dumps(actual, indent=2, allow_nan=False)
        compact = re.sub(r'\[[^\[\]]*\]', lambda m: json.dumps(json.loads(m[0])), raw)
        args.out.write_text(compact+'\n')
    else:
        recorded = json.loads(DATA.read_text())

        def check(a, b):
            for key, x in a.items():
                if key in ('direct', 'projected') or key.endswith('_s'):
                    continue
                if isinstance(x, dict):
                    check(x, b[key])
                elif key == 'path':
                    if len(x) != len(b[key]):
                        raise ValueError('changed number of adaptive steps')
                    for u, v in zip(x, b[key]):
                        check(u, v)
                else:
                    np.testing.assert_allclose(x, b[key], atol=1e-7, rtol=0.)
        for group in ('water', 'clusters'):
            if group in actual:
                check(actual[group], recorded[group])


if __name__ == '__main__':
    main()
