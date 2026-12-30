"""Measure the batched CIM dipole adjoint against the literal orbital tape.

    python -m benchmarks.cim_grad_tail --gpu
"""
import argparse
import gc
import json
import time
import tracemalloc

import numpy as np

from electrolites._cim_tail import dipole_tail
from electrolites.dlpno import reverse as ad


def _literal(data, near):
    energy = ad.Variable(np.asarray(0.))
    for i, j in zip(*np.where(np.triu(~near, 1))):
        ra, fa, da, va = data[i]
        rb, fb, db, vb = data[j]
        dr = ra-rb
        rr = dr @ dr
        v = da.T @ (np.eye(3)-3*dr[:, None]*dr[None, :]/rr) @ db
        t = v.v/(np.diag(va.v)[:, None]+np.diag(vb.v)-fa.v-fb.v)
        energy += (t*(va @ t+t @ vb-(fa+fb)*t-2*v)).sum()/rr**3
    return energy


def measure(n, rank, gpu):
    rng = np.random.default_rng(115)
    data = {}
    for i in range(n):
        size = rank+i % 2
        center = np.array([2.4*i, np.sin(i), np.cos(i)])
        data[i] = tuple(map(ad.Variable, (center, np.asarray(-.7-.25*rng.random()),
                                           rng.normal(size=(3, size)),
                                           np.diag(.1+rng.random(size)))))
    near = np.eye(n, dtype=bool)
    leaves = [x for row in data.values() for x in row]
    out = dict(orbitals=n, widths=[rank, rank+1], pairs=n*(n-1)//2)

    def check(label, xp):
        stats = {}

        def run():
            if xp is None:
                e = _literal(data, near)
            else:
                e = dipole_tail(xp, near, data, 1., stats, 10000)
            return float(e.v), ad.gradients(e, leaves)

        if xp is not None and xp is not np:
            run()          # CUDA context and kernel compilation
        gc.collect()
        start = time.perf_counter()
        e, bars = run()
        stats['seconds'] = time.perf_counter()-start
        if xp is None or xp is np:
            gc.collect()
            tracemalloc.start()
            try:
                run()
                stats['peak_traced_host_bytes'] = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        out[label] = stats
        return e, bars

    energy, ref = check('literal', None)
    backends = [np]
    if gpu:
        import cupy
        backends.append(cupy)
    for xp in backends:
        e, bars = check(xp.__name__, xp)
        error = max(float(abs(a-b).max()) for a, b in zip(ref, bars))
        out[xp.__name__].update(energy_error=e-energy, max_source_error=error)
        if max(abs(e-energy), error) > 1e-10:
            raise RuntimeError('dipole adjoint disagreement')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=48)
    p.add_argument('--rank', type=int, default=12)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if args.n < 2 or args.rank < 1:
        p.error('use at least two LMOs and one virtual')
    print(json.dumps(measure(args.n, args.rank, args.gpu), indent=2))


if __name__ == '__main__':
    main()
