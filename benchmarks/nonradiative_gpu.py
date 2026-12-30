"""Synchronized nonradiative rate timings on supplied modes, including host transfers."""
import argparse
import json
import os
from time import perf_counter

import numpy as np
import scipy

from electrolites import nonradiative as nr


def cases():
    rng = np.random.default_rng(7843)

    def complex_array(shape, scale):
        return scale*(rng.normal(size=shape)+1j*rng.normal(size=shape))

    def model(n, mixed=False):
        freq = np.linspace(470., 1840., n)
        model = dict(frequency=freq, displacement=.31*rng.normal(size=n), e00=4180.,
                     temperature=415., gamma=78., sigma=51.)
        if mixed:
            model.update(initial_frequency=freq*rng.uniform(.8, 1.2, n),
                         duschinsky=np.linalg.qr(rng.normal(size=(n, n)))[0])
        return model

    def spin(n, mixed=False):
        return dict(model(n, mixed), soc=complex_array(3, 2.2), initial='triplet',
                    soc_derivative=complex_array((3, n), .5))

    def slopes():
        a = complex_array((2, 2, 2), 140.)
        return a+a.swapaxes(0, 1).conj()

    small = dict(frequency=[890.], displacement=[.48], e00=1020., gamma=0., sigma=120.,
                 soc=[1.j, -.42, .5j], initial='singlet')
    parallel = dict(spin(72), gamma=32., sigma=0.)
    mixed = spin(6, True)
    # Joint oscillator matrix has order 36, larger than a warp.
    wide = dict(model(18, True), gamma=235., sigma=155., nac=complex_array(18, .003))
    split = dict(model(12), gamma=0., sigma=160., nac=complex_array((8, 10, 12), .003),
                 initial_offsets=np.diag(np.linspace(-2700., 2700., 10)), e00=-710.,
                 final_offsets=np.diag(np.linspace(-785., 785., 8)))
    group = dict(model(4, True), initial_offsets=np.diag(np.arange(5)*7.5),
                 final_offsets=np.diag(np.arange(4)*9.2), nac=complex_array((4, 5, 4), .003))
    ladder = dict(frequency=[774., 1065.], levels=[24, 24], nac=complex_array((2, 2, 2), .003),
                  initial_hamiltonian=np.diag([2950., 3010.]), initial_slopes=slopes(),
                  final_hamiltonian=np.diag([0., 44.]), final_slopes=slopes(),
                  temperature=390., gamma=68., sigma=35.)
    return dict(small=(nr.isc, small), parallel=(nr.isc, parallel), mixed=(nr.isc, mixed),
                wide=(nr.ic, wide), split=(nr.ic_subspace, split), group=(nr.ic_subspace, group),
                ladder=(nr.ic_vibronic, ladder))


def measure(api, options, repeat):
    import cupy as cp

    def timed(backend):
        times = []
        for _ in range(repeat+1):
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            result = api(**options, backend=backend)
            cp.cuda.get_current_stream().synchronize()
            times.append(perf_counter()-start)
        return result, times[0], float(np.median(times[1:]))

    cpu, first_cpu, host = timed('cpu')
    gpu, first_gpu, device = timed('gpu')
    errors = {}
    for key in ('rate', 'sublevel_rates', 'rate_fc', 'rate_ht', 'pair_rates', 'initial_levels',
                'final_levels', 'weights', 'boundary_population'):
        if key in cpu:
            peak = np.max(abs(cpu[key]))
            errors[key] = float(np.max(abs(cpu[key]-gpu[key]))/(peak or 1.))
    edge = {}
    if 'boundary_population' in cpu:
        edge = dict(cpu_boundary=cpu['boundary_population'].tolist(),
                    gpu_boundary=gpu['boundary_population'].tolist())
    return dict(process=cpu['process'], modes=len(cpu['frequency']), repeat=repeat,
                pairs=cpu['pair_rates'].size if 'pair_rates' in cpu else None,
                dimension=len(cpu['initial_levels']) if 'levels' in cpu else None,
                cpu_points=cpu.get('quadrature_points'), gpu_points=gpu.get('quadrature_points'),
                cpu_first_s=first_cpu, gpu_first_s=first_gpu, cpu_median_s=host, gpu_median_s=device,
                cpu_rate=cpu['rate'], gpu_rate=gpu['rate'], speedup=host/device, errors=errors, **edge)


def tail_sum(model, cutoff=75):
    """Independent three-mode thermal sum for the printed Gaussian ISC tail."""
    from pyscf.data import nist
    from scipy.special import voigt_profile
    from scipy.stats import skellam

    f, k = model['frequency'], model['displacement']
    if len(f) != 3 or model['gamma'] or 'duschinsky' in model:
        raise ValueError('the independent Gaussian tail control has changed')
    kt = nist.BOLTZMANN*nist.HARTREE2WAVENUMBER*model['temperature']/nist.HARTREE2J
    q = np.exp(-f/kt)
    s = .5*k**2/(1-q)
    n = np.arange(-(cutoff//12), cutoff)
    # A mode with exactly zero displacement has a point mass at zero.
    p = np.column_stack([skellam.pmf(n, a, a*b) if a else n == 0 for a, b in zip(s, q)])
    prob = np.einsum('i,j,k->ijk', *p.T)
    if not abs(prob.sum()-1) < 1.e-13:
        raise ValueError('increase oscillator cutoff')
    levels = n[:, None, None]*f[0]+n[None, :, None]*f[1]+n*f[2]
    density = (prob*voigt_profile(model['e00']-levels, model['sigma'], 0.)).sum()
    return 4*np.pi**2*nist.LIGHT_SPEED_SI*100*density*(model['weights'] @ abs(model['soc'])**2)


def archive():
    """Run both integrators on identical modes, couplings and gaps."""
    from benchmarks import nonradiative as bench

    for name, row in json.loads(bench.DATA.read_text())['cases'].items():
        if row.get('ht_step'):
            # The archive rounds SOC derivatives. Keep all displaced
            # electronic calculations fixed across the two integrations.
            cpu = bench.run(row)
            keys = ['initial', 'frequency', 'displacement', 'e00', 'soc', 'soc_derivative',
                    'temperature', 'gamma', 'sigma', 'measure']
            if 'duschinsky' in cpu:
                keys.extend(('duschinsky', 'initial_frequency'))
            gpu = nr.isc(**{k: cpu[k] for k in keys}, backend='gpu')
        else:
            cpu, gpu = [bench.replay(row, spectral_backend=b) for b in ('cpu', 'gpu')]
        ref = bench.compare(row, gpu)
        delta = abs(cpu['rate']-gpu['rate'])
        item = dict(case=name, source='electronic' if row.get('ht_step') else 'printed',
                    cpu_rate=cpu['rate'], gpu_rate=gpu['rate'], orca_rate=ref['reference'],
                    orca_grid_change=ref['time_grid'], gpu_orca_relative=ref['relative'],
                    gpu_cpu_absolute=delta, gpu_cpu_relative=delta/cpu['rate'] if cpu['rate'] else None)
        if name in ('isc-tail', 'ic-window-h2o', 'ic-window-h2o-parallel'):
            # Independently rebuild the surface. The two water IC rows
            # have identical electronic inputs but different mode ordering
            # in the archived displaced-state oscillator models.
            fresh = bench.run(row, spectral_backend='gpu')
            item.update(recomputed_gpu_rate=fresh['rate'], recomputed_gap=fresh['e00'])
            if name == 'isc-tail':
                keys = ('initial', 'frequency', 'displacement', 'soc', 'temperature', 'gamma', 'sigma', 'measure')
                fixed = nr.isc(**{k: fresh[k] for k in keys}, e00=row['e00'], backend='gpu')
                item.update(skellam=[tail_sum(cpu, n) for n in (75, 104)],
                            recomputed_skellam=tail_sum(fresh), fixed_gap_gpu_rate=fixed['rate'],
                            fixed_gap_skellam=tail_sum(fixed))
        if name == 'ic-nh3-mixed':
            keys = ('frequency', 'initial_frequency', 'duschinsky', 'displacement', 'e00',
                    'nac', 'temperature', 'gamma', 'sigma')
            model = {k: gpu[k] for k in keys}
            item.update(normalized_gpu_rate=nr.ic(**model, backend='gpu')['rate'],
                        jacobian=abs(np.linalg.det(gpu['duschinsky'])))
        yield item


if __name__ == '__main__':
    import cupy as cp

    models = cases()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--case', action='append', choices=models)
    mode.add_argument('--archive', action='store_true', help='check all archived controls without timing')
    parser.add_argument('--repeat', type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    if args.archive:
        rows = list(archive())
    else:
        rows = [dict(case=name, **measure(*models[name], args.repeat)) for name in args.case or models]
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    threads = {k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    result = dict(gpu=device['name'].decode(), cupy=cp.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, cuda=cp.cuda.runtime.runtimeGetVersion(), **threads, rows=rows)
    print(json.dumps(result, indent=2, allow_nan=False))
