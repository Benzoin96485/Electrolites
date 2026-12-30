"""ASA thermal trace control and synchronized profile timings on CPU and one CUDA GPU."""
import argparse
import json
import os
from time import perf_counter

import numpy as np

from benchmarks import asa_ht, asa_thermal
from electrolites import _vibronic as vib, asa, vibronic


def trace_case():
    """Two-leg Gaussian trace with a low-frequency thermally populated mode."""
    n = 18
    g, e = np.linspace(6., 990., n), np.linspace(200., 1450., n)
    j = np.linalg.qr(np.random.default_rng(334).normal(size=(n, n)))[0]
    aa, ab, bb, a, b, c = vib._overlap(g, e, j, np.linspace(-.3, .3, n), False)
    d = np.block([[aa, ab], [ab.T, bb]])
    z = np.exp(1j*np.outer([0., .001, .034, .103], np.r_[g, -e]))
    population = np.exp(-g/(vibronic._KT*500.))
    z[:, :n] *= population
    c += np.log1p(-population).sum()
    return z, d, np.r_[a, b], c


def zero_time_trace():
    """At t=0 the determinant roots are positive and the trace should be one."""
    import cupy as cp
    from mpmath import mp

    from electrolites import _asa_gpu

    z, d, bias, c = trace_case()
    cpu = vib.gaussian(z, d, bias, c)[0][0]
    gpu = _asa_gpu._gaussian(cp.asarray(z), cp.asarray(d), cp.asarray(bias), c)[0][0].get()
    # Keep the same double-precision overlap data. Changing precision only
    # for the contraction separates determinant errors from input roundoff.
    with mp.workdps(70):
        w = mp.diag(z[0].real.tolist())
        wd = w*mp.matrix(d.tolist())
        b = mp.matrix(bias.tolist())
        eye = mp.eye(len(d))
        q = mp.lu_solve(eye-wd, w*b)
        exact = mp.exp(mp.mpf(float(c))+(b.T*q)[0])/mp.sqrt(mp.det(eye-wd)*mp.det(eye+wd))
        return dict(exact_trace=1., cpu=float(cpu.real), gpu=float(gpu.real),
                    contraction_70_digits=mp.nstr(exact, 40))


def cases():
    small = dict(frequency=[740., 1220.], displacement=[.7, 1.1], e00=18500., dipole=.85,
                 gamma=140., grid=np.linspace(15800., 23000., 41), order=1)
    tiny = dict(small, frequency=[740.], displacement=[.7], grid=np.linspace(17800., 20000., 3))
    rng = np.random.default_rng(412)
    dense = dict(small, frequency=np.linspace(455., 1590., 12),
                 displacement=rng.normal(scale=.31, size=12), order=2, gamma=95.,
                 grid=np.linspace(15800., 23000., 1601))
    irregular = dict(dense, grid=np.sort(rng.uniform(15800., 23000., 1601)))
    mixed = dict(asa_thermal.example('shared', 'isotropic'), order=2, branches='all',
                 grid=np.linspace(16600., 21400., 801), laser=np.linspace(16900., 21300., 581),
                 gamma=[95., 110.], thermal_tol=1.e-10)
    ht = dict(asa_ht.example('independent', 'isotropic'), order=2, branches='all',
              thermal_tol=1.e-10)
    return dict(tiny=tiny, small=small, dense=dense, irregular=irregular, mixed=mixed, ht=ht)


def measure(options, repeat):
    import cupy as cp

    def timed(backend):
        times = []
        for _ in range(repeat+1):
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            result = asa.profiles(**options, backend=backend)
            cp.cuda.get_current_stream().synchronize()
            times.append(perf_counter()-start)
        return result, times[0], float(np.median(times[1:]))

    cpu, first_cpu, host = timed('cpu')
    gpu, first_gpu, device = timed('gpu')

    def error(key):
        ref = cpu[key]
        return float((abs(gpu[key]-ref).max(axis=0)/ref.max(axis=0)).max())

    return dict(samples=len(cpu['grid']), lasers=len(cpu['laser']), lines=len(cpu['shift']),
                modes=len(cpu['frequency']), levels=len(cpu['population']), repeat=repeat,
                cpu_first_s=first_cpu, gpu_first_s=first_gpu, cpu_median_s=host, gpu_median_s=device,
                speedup=host/device, absorption=error('components'), raman=error('raman'),
                diagonal=error('raman_diagonal'))


if __name__ == '__main__':
    import cupy as cp

    parser = argparse.ArgumentParser(description=__doc__)
    models = cases()
    parser.add_argument('--case', action='append', choices=models)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--trace', action='store_true', help='check the zero-time trace with mpmath')
    args = parser.parse_args()
    if args.trace:
        print(json.dumps(zero_time_trace(), indent=2, allow_nan=False))
        raise SystemExit
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    threads = {k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    result = dict(gpu=device['name'].decode(), cupy=cp.__version__, numpy=np.__version__,
                  cuda=cp.cuda.runtime.runtimeGetVersion(), **threads)
    result['rows'] = [dict(case=name, **measure(models[name], args.repeat)) for name in args.case or models]
    print(json.dumps(result, indent=2, allow_nan=False))
