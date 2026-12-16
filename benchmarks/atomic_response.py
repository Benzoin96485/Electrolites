"""Check atomic electric moments and field derivatives against ORCA 7."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np

from benchmarks.atomic_properties import CASES, converge, molecule
from electrolites import atomic_response

NAMES = [name for name, case in CASES.items() if 'polarizability' in case]


def errors(name, x):
    ref = CASES[name]
    q = x['quadrupole'][:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    values = dict(dipole=x['dipole'], quadrupole=q, polarizability=x['orca_components'],
                  analytic=x['analytic'])
    return {key: float(np.max(abs(a-ref[key]))) for key, a in values.items()}


def run(name, gpu=False, level=5, repeats=1):
    mf = converge(molecule(name))
    if gpu:
        import cupy as cp
        mf = mf.to_gpu()
    for rep in range(repeats):
        t = perf_counter()
        x = atomic_response.analyze(mf, level=level)
        elapsed = perf_counter()-t
        assert x['backend'] == ('gpu' if gpu else 'cpu')
        result = dict(name=name, backend=x['backend'], level=level, rep=rep,
                      seconds=elapsed, errors=errors(name, x), residual=x['residual'],
                      quadrature=float(abs(x['quadrature_error']).max()),
                      analytic=x['analytic'].tolist(), components=x['orca_components'].tolist(),
                      peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        if gpu:
            result['device_pool_MiB'] = cp.get_default_memory_pool().total_bytes()/2**20
        print('RESULT', json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or set(args.cases) - set(NAMES):
        parser.error('use positive repeats and cases from ' + ', '.join(NAMES))
    for name in args.cases or NAMES:
        run(name, args.gpu, args.level, args.repeats)
