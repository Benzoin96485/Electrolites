"""Time full and directional responses on one solvated chloride per seed.

Use --seeds with the B3LYP5 ORCA directory from mossbauer_water to
rebuild. Select the A100 archive or GPU calculation with --gpu.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from pyscf import lib

from benchmarks import mossbauer_mirror as mirror
from electrolites import _nuclear_response as nr, mossbauer as mb


DATA = mirror.DATA.with_name('mossbauer_modes.json')
GPU_DATA = mirror.DATA.with_name('mossbauer_modes_gpu.json')


def measure(mf, direction, gpu):
    """Count operator applications, including residual checks and refinement."""
    timing = dict(rhs=[], products=0, vectors=0)
    solve = nr._solve

    def instrument(op, b, *args, **kwargs):
        timing['rhs'].append(b.shape[0])

        def apply(x):
            timing['products'] += 1
            timing['vectors'] += x.shape[0]
            return op(x)

        return solve(apply, b, *args, **kwargs)

    def sync():
        if gpu:
            import cupy
            cupy.cuda.get_current_stream().synchronize()

    with patch.object(nr, '_solve', instrument):
        sync()
        t = perf_counter()
        row, = mb.gradients(mf, directions=direction)
        sync()
        timing['seconds'] = perf_counter()-t
    timing['residual'] = row['response_residual']
    timing['backend'] = row['backend']
    return row, timing


def pair(mf, sign, direction, gpu=False):
    """Alternate call order between the two branches. Use a common reference."""
    if gpu:
        mf = mf.to_gpu()
    site, = mb.analyze(mf)
    if np.sign(site['V'][0, 2]) != -sign:
        raise ValueError('check chloride electronic state')
    timing, outputs = {}, {}
    order = ['full', 'projected'] if sign < 0 else ['projected', 'full']
    for key in order:
        u = direction if key == 'projected' else None
        row, timing[key] = measure(mf, u, gpu)
        print(sign, key, timing[key], flush=True)
        outputs[key] = {}
        for name in ('dV', 'drho0', 'd_dEQ_mm_s'):
            out = row[name]
            if u is None:
                out = np.einsum('ax...,ax->...', out, direction)
            else:
                out = out[0]
            outputs[key][name] = np.asarray(out).tolist()
    return dict(V=site['V'].tolist(), threads=lib.num_threads(), order=order,
                timing=timing, derivatives=outputs)


def errors(case):
    v = case['V']
    a, b = [dict(V=v, **case['derivatives'][name]) for name in ('full', 'projected')]

    def profile(row):
        return mb.spectrum_gradient(row, mirror.GRID, direction=mirror.BEAM,
                                    shift_mm_s=0.)['derivative']

    result = {key: float(np.max(abs(np.subtract(a[key], b[key]))))
              for key in ('dV', 'drho0', 'd_dEQ_mm_s')}
    result['profile'] = float(max(abs(profile(a)-profile(b))))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.seeds:
        data = {}
        for sign in mirror.SIGNS:
            mol, dm, u = mirror.cl.initial(args.seeds, 'tz', sign, 0.)
            data[str(sign)] = pair(mirror.tight_reference(mol, dm), sign, u, args.gpu)
    else:
        data = json.loads((GPU_DATA if args.gpu else DATA).read_text())
    for sign, case in data.items():
        ta, tb = (case['timing'][k] for k in ('full', 'projected'))
        print('seed', sign, 'full and directional times', ta['seconds'], tb['seconds'],
              'ratio', ta['seconds']/tb['seconds'], 'max errors', errors(case))
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
