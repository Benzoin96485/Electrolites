"""Four-mode pyrazine benchmark and an independent parity-reduced exponential.

    python -m benchmarks.ic_dynamics published --sparse
    python -m benchmarks.ic_dynamics small medium published large larger extended --gpu-only
    python -m benchmarks.ic_dynamics small --cpu-only --sparse

See docs/M3_IC_DYNAMICS.md. The parameters are those of G. A. Worth,
QUANTICS, Figs. 4 and 6 in https://discovery.ucl.ac.uk/id/eprint/10089048/1/paper_revised.pdf
"""
import argparse
import json
from time import perf_counter

import numpy as np
from scipy import constants, sparse
from scipy.sparse.linalg import expm_multiply

from electrolites import nonradiative as nr

# Modes 10a, 6a, 1 and 9a. Energy constants in eV.
FREQ = np.array([.09357, .0740, .1273, .1568])
DELTA = .46165
COUPLING = .1825
KAPPA = np.array([[-.0964, .0470, .1594], [.1194, .2012, .0484]])
LEVELS = dict(tiny=(2, 2, 2, 2), small=(6, 6, 6, 6), medium=(12, 12, 12, 12),
              published=(22, 32, 21, 12), large=(24, 34, 23, 16), larger=(28, 36, 24, 18),
              extended=(32, 40, 28, 20), extra=(36, 44, 30, 24),
              fine=(40, 48, 32, 26), finest=(44, 52, 34, 28))
EV_TO_CM = constants.e/(constants.h*constants.c*100)


def pyrazine(levels):
    """Electronic order S1, S2. Start on S2 in the oscillator vacuum."""
    g = np.zeros((2, 2, 4))
    g[0, 1, 0] = g[1, 0, 0] = COUPLING
    g[0, 0, 1:], g[1, 1, 1:] = KAPPA
    return dict(frequency=EV_TO_CM*FREQ, hamiltonian=EV_TO_CM*np.diag([-DELTA, DELTA]),
                slopes=EV_TO_CM*g, initial=2, levels=levels)


def parity_reference(levels, *, stop=120., samples=13):
    """Explicit Kronecker construction in eV, propagated with SciPy's scaled Taylor method.

    Every off-diagonal term changes n_10a by one. In the sector
    reached from the S2 vacuum the electronic state is fixed by
    the parity of n_10a. Eliminate that state index entirely.
    """
    z = np.indices(levels).reshape(4, -1)
    sheet = 1-z[0] % 2
    h = sparse.diags(FREQ @ z + DELTA*(2*sheet-1), format='csr')
    for m, n in enumerate(levels):
        q = np.sqrt(np.arange(1, n)*.5)
        ladder = sparse.diags([q, q], [-1, 1])
        x = sparse.kron(sparse.eye(int(np.prod(levels[:m]))), ladder, format='csr')
        x = sparse.kron(x, sparse.eye(int(np.prod(levels[m+1:]))), format='csr')
        h += COUPLING*x if m == 0 else sparse.diags(KAPPA[sheet, m-1]) @ x
    vac = np.zeros(h.shape[0])
    vac[0] = 1.
    generator = (-1j*constants.e*1.e-15/constants.hbar)*h
    rows = expm_multiply(generator, vac, start=0., stop=stop, num=samples,
                         traceA=generator.diagonal().sum())
    p = abs(rows)**2
    return dict(s2=p @ sheet, autocorrelation=rows[:, 0], occupation=p @ z.T)


def _checks(result, reference):
    n = (len(result['time_fs'])-1)//(len(reference['s2'])-1)
    return dict(s2=float(max(abs(reference['s2']-result['population'][::n, 1]))),
                autocorrelation=float(max(abs(reference['autocorrelation']-result['autocorrelation'][::n]))),
                occupation=float(abs(reference['occupation']-result['occupation'][::n]).max()),
                coherence=float(max(abs(result['electronic_density'][:, 0, 1]))))


def measure(case, backend, repeat=1):
    """Wall time in seconds including setup, observables and host results."""
    levels = LEVELS[case]
    opts = pyrazine(levels)

    def sync():
        if backend == 'gpu':
            import cupy
            cupy.cuda.get_current_stream().synchronize()

    elapsed = []
    times = np.arange(241)*.5
    for _ in range(repeat):
        sync()
        start = perf_counter()
        result = nr.ic_dynamics(**opts, time_fs=times, backend=backend,
                                max_dimension=2*int(np.prod(levels)))
        sync()
        elapsed.append(perf_counter()-start)
    s2 = result['population'][:, 1]
    row = dict(case=case, backend=backend, levels=levels, dimension=result['dimension'],
               elapsed=elapsed, median=float(np.median(elapsed)), s2=s2[::20].tolist(),
               boundary=result['boundary_population'].max(axis=0).tolist(),
               residual=float(np.linalg.norm(result['boundary_residual'], axis=1).max()),
               occupation=result['occupation'][-1].tolist(), norm=result['max_norm_error'],
               energy=result['max_energy_drift'], terms=sum(result['chebyshev_orders']),
               truncation=result['truncation_bound'])
    return row, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases', choices=LEVELS, nargs='+')
    which = p.add_mutually_exclusive_group()
    which.add_argument('--cpu-only', action='store_true')
    which.add_argument('--gpu-only', action='store_true')
    p.add_argument('--sparse', action='store_true')
    p.add_argument('--repeat', type=int, default=1)
    args = p.parse_args()
    if args.repeat < 1:
        p.error('--repeat must be positive')
    backends = ['cpu'] if args.cpu_only else ['gpu'] if args.gpu_only else ['cpu', 'gpu']
    previous = {}
    for backend in backends:
        # Warm up libraries and kernels, without using any timed vectors.
        nr.ic_dynamics(**pyrazine((4, 4, 4, 4)), time_fs=np.arange(18), backend=backend)
    for case in args.cases:
        ref = None
        if args.sparse:
            start = perf_counter()
            ref = parity_reference(LEVELS[case])
            print(json.dumps(dict(case=case, backend='parity', elapsed=perf_counter()-start,
                                  s2=ref['s2'].tolist())), flush=True)
        cpu = None
        for backend in backends:
            row, result = measure(case, backend, args.repeat)
            pop = result['population'][:, 1]
            if backend in previous:
                key, values = previous[backend]
                row.update(previous=key, change=float(max(abs(pop-values))))
            previous[backend] = case, pop
            if ref is not None:
                row['errors'] = _checks(result, ref)
            if backend == 'cpu':
                cpu = result
            elif cpu is not None:
                keys = ('electronic_density', 'occupation', 'coordinate', 'momentum',
                        'autocorrelation', 'boundary_residual', 'final_packet')
                row['cpu_errors'] = {k: float(abs(cpu[k]-result[k]).max()) for k in keys}
            print(json.dumps(row, allow_nan=False), flush=True)
            if (row['norm'] > 1.e-9 or row['energy'] > 1.e-6
                    or max(row.get('errors', {}).values(), default=0.) > 1.e-8
                    or max(row.get('cpu_errors', {}).values(), default=0.) > 1.e-8):
                raise RuntimeError('failed pyrazine propagation control')


if __name__ == '__main__':
    main()
