"""Projected UCCSD EE payload and host/device throughput on one GPU node."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto, lib, scf

from electrolites import local_uee_pair as ee, local_ueom_pair as pair
from .local_eom_pair import _max
from .local_uee_pair import ATOM, CUTS
from .local_ueom_pair import _solver


def _measure(cp, ref, space, backend):
    def sync():
        if backend == 'gpu':
            cp.cuda.get_current_stream().synchronize()

    pool = cp.get_default_memory_pool()
    gc.collect()
    sync()
    before = pool.used_bytes()
    start = perf_counter()
    p = ee.Problem(ref, mode='projected', backend=backend)
    p.prepare(space)
    sync()
    setup = perf_counter()-start
    data = dict(setup_s=round(setup, 6), cache_bytes=p.cache_bytes,
                resident_bytes=pool.used_bytes()-before, batches={})
    results = {}
    for n in (2, 8):
        x = np.random.default_rng(781).normal(size=(n, space.size))
        times = []
        for k in range(6):
            start = perf_counter()
            y = p.action(space, x)
            z = p.action(space, x, left=True)
            sync()
            times.append(perf_counter()-start)
        results[n] = y, z
        data['batches'][str(n)] = dict(first_s=round(times[0], 6),
                                       median_s=round(float(np.median(times[1:])), 6))
    return data, results


def run(cp, basis):
    mol = gto.M(atom=ATOM, basis=basis, spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('UHF failed')
    solver = _solver(mf, 'qro', tight=True, ensure_minimum=True, **CUTS)
    ref = pair.from_dlpno(solver)
    rows = []
    for full in (False, True):
        space = ee.Space.from_reference(ref, full=full)
        a, r = _measure(cp, ref, space, 'cpu')
        b, q = _measure(cp, ref, space, 'gpu')
        error = max(_max(np.subtract(r[n], q[n])) for n in r)
        if error > 1e-10 or not b['resident_bytes'] >= a['cache_bytes'] == b['cache_bytes']:
            raise RuntimeError('device action or residency check failed')
        rows.append(dict(basis=basis, dim=space.size, full=full, error=error, cpu=a, gpu=b))
        print(rows[-1], flush=True)
    return rows


if __name__ == '__main__':
    import cupy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cupy.cuda.Device().synchronize()
    device = cupy.cuda.runtime.getDeviceProperties(0)['name'].decode()
    rows = run(cupy, '6-31g')+run(cupy, 'def2-svp')
    data = dict(device=device, cupy=cupy.__version__, threads=lib.num_threads(), rows=rows)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
