"""Synchronized ESD profile timings and CPU/CUDA comparisons of stored ORCA inputs."""
import argparse
import json
import os
from time import perf_counter

import numpy as np
import scipy

from electrolites import chiroptical, phosphorescence, vibronic


def cases():
    """Small scans, larger parallel scans and dense two-surface contractions."""
    rng = np.random.default_rng(6012)

    def moment(shape, size):
        return size*(rng.normal(size=shape)+1j*rng.normal(size=shape))

    def model(n, points, mixed=False):
        freq = np.linspace(390., 1870., n)
        options = dict(frequency=freq, displacement=rng.normal(scale=.35, size=n),
                       transition_dipole=moment(3, .4), dipole_derivative=moment((n, 3), .08),
                       temperature=412., grid=np.linspace(13000., 27900., points),
                       e00=20400., gamma=80., sigma=45.)
        if mixed:
            options.update(excited_frequency=freq*rng.uniform(.84, 1.2, n),
                           duschinsky=np.linalg.qr(rng.normal(size=(n, n)))[0])
        return options

    tiny = dict(frequency=[945.], displacement=[-.52], transition_dipole=[.64, -.41, .17],
                e00=21000., gamma=120., grid=[18670., 21120., 22830.])
    parallel = model(12, 2049)
    irregular = dict(parallel, grid=np.sort(rng.uniform(13000., 27900., 2049)))
    large = model(72, 16385)
    mixed = model(6, 2049, True)
    triplet = dict(model(3, 1537, True), e00=[20400., 20401., 20403.],
                   transition_dipole=moment((3, 3), 5.e-5),
                   dipole_derivative=moment((3, 3, 3), 7.e-6))
    paired = dict(mixed, magnetic_dipole=moment(3, .08), magnetic_derivative=moment((6, 3), .012),
                  dipole_origin='excited')
    # This joint oscillator matrix has order 36, larger than a warp.
    wide = dict(model(18, 2049, True), gamma=230., sigma=145.)
    return dict(tiny=(vibronic, tiny), parallel=(vibronic, parallel), irregular=(vibronic, irregular),
                large=(vibronic, large), mixed=(vibronic, mixed),
                wide=(vibronic, wide), triplet=(phosphorescence, triplet), paired=(chiroptical, paired))


def errors(cpu, gpu, keys):
    """Peak-normalize each channel separately, including each sublevel."""
    result = {}
    for key in keys:
        if key not in cpu:
            continue
        a, b = np.atleast_1d(cpu[key]), np.atleast_1d(gpu[key])
        axis = -1 if not key.endswith('rates') else ()
        peak = np.max(abs(a), axis=axis)
        delta = np.max(abs(a-b), axis=axis)
        result[key] = float(np.max(delta/np.where(peak == 0., 1., peak)))
    return result


_CHANNELS = {
    vibronic: ('absorption', 'fluorescence', 'absorption_fc', 'fluorescence_fc',
               'absorption_ht', 'fluorescence_ht', 'oscillator_strength', 'radiative_rate'),
    phosphorescence: ('phosphorescence', 'phosphorescence_fc', 'phosphorescence_ht',
                      'sublevel_phosphorescence', 'sublevel_rates', 'radiative_rate'),
    chiroptical: ('cd', 'cpl', 'cd_fc', 'cd_ht', 'cpl_fc', 'cpl_ht', 'sublevel_cd', 'sublevel_cpl',
                  'differential_oscillator_strength', 'differential_rate',
                  'sublevel_differential_rates', 'radiative_rate'),
}


def measure(api, options, repeat):
    import cupy as cp

    def timed(backend):
        times = []
        for _ in range(repeat+1):
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            result = api.spectrum(**options, backend=backend)
            cp.cuda.get_current_stream().synchronize()
            times.append(perf_counter()-start)
        return result, times[0], float(np.median(times[1:]))

    cpu, first_cpu, host = timed('cpu')
    gpu, first_gpu, device = timed('gpu')
    return dict(samples=len(cpu['grid']), modes=len(cpu['mode_frequency']), repeat=repeat,
                cpu_points=np.asarray(cpu['quadrature_points']).tolist(),
                gpu_points=np.asarray(gpu['quadrature_points']).tolist(),
                cpu_first_s=first_cpu, gpu_first_s=first_gpu, cpu_median_s=host, gpu_median_s=device,
                speedup=host/device, errors=errors(cpu, gpu, _CHANNELS[api]))


def archive():
    """Apply both integrators to identical modes and tabulated transition moments."""
    from benchmarks import chiroptical as ch, phosphorescence as ph, vibronic as vb

    for api, bench in ((vibronic, vb), (phosphorescence, ph), (chiroptical, ch)):
        rows = vb.cases() if bench is vb else json.loads(bench.DATA.read_text())['cases']
        replay = ch.replay_ht if bench is ch else bench.run
        for name, row in rows.items():
            if bench is ch and row['ht_step'] is None:
                continue
            cpu, gpu = [replay(row, spectral_backend=backend) for backend in ('cpu', 'gpu')]
            if bench is vb:
                # The two original scans have different grids and sometimes moments.
                values = {}
                for channel in ('absorption', 'fluorescence'):
                    keys = [channel, channel+'_fc', channel+'_ht',
                            'oscillator_strength' if channel == 'absorption' else 'radiative_rate']
                    values.update(errors(cpu[channel], gpu[channel], keys))
            else:
                values = errors(cpu, gpu, _CHANNELS[api])
            yield dict(model=api.__name__, case=name, errors=values)


def sih2_sum():
    """Resolve the largest archived CPU/CUDA discrepancy by a third calculation.

    For this cold, low-energy phosphorescence example the initial excited
    vibrational vacuum suffices. Directly integrate oscillator wavefunctions
    in the ground frame and the photon rate over the finite window.
    """
    from pyscf.data import nist
    from scipy.integrate import quad
    from scipy.special import voigt_profile

    from benchmarks import asa_thermal, phosphorescence as ph

    row = json.loads(ph.DATA.read_text())['cases']['sih2']
    ground = np.array(row['frequency'][-3:])
    excited = np.array(row['triplet']['frequency'][-3:])
    gap, sigma = row['e00'], row['sigma']
    wn = nist.HARTREE2WAVENUMBER
    kt = nist.BOLTZMANN*row['vibrational_temperature']*wn/nist.HARTREE2J
    omitted = np.exp(-excited/kt).sum()  # upper bound on non-vacuum probability
    if omitted > 1.e-22 or row['gamma'] != 0.:
        raise ValueError('the cold Gaussian SiH2 control has changed')
    # The archive gives Q_e as a function of Q_g. Invert and convert K
    # to dimensionless ground coordinates for the independent Hermite sum.
    j = np.linalg.inv(row['triplet_rotation'])
    k = -(np.sqrt(ground[:, None]/excited)*j) @ row['triplet_displacement']
    cutoff = gap+12*sigma
    levels = np.indices(tuple((cutoff/ground).astype(int)+1)).reshape(3, -1).T
    levels = levels[levels @ ground <= cutoff]
    v = asa_thermal._quadrature(ground, excited, k, j, levels, np.zeros((1, 3), int))[:, 0]
    weights = abs(np.linalg.det(j))*v**2  # original oscillator measure dQ_g
    centers = gap-levels @ ground
    grid = np.linspace(*row['grid'])
    mu = ph._complex(np.array([level['dipole'] for level in row['levels']]))
    strength = (abs(mu)**2).sum(axis=1)

    def photons(x):
        density = voigt_profile(np.asarray(x)[..., None]-centers, sigma, 0.) @ weights
        return 4./3*nist.ALPHA**3*(x/wn)**3*nist.HARTREE2J/nist.HBAR*density

    rate = quad(photons, grid[0], grid[-1], epsabs=1.e-10, epsrel=1.e-13)[0]
    power = photons(grid)*grid*nist.HARTREE2J/wn
    result = dict(final_states=len(levels), omitted_probability_bound=float(omitted),
                  rates=(strength*rate).tolist())
    for backend in ('cpu', 'gpu'):
        value = ph.run(row, spectral_backend=backend)
        delta = abs(value['sublevel_phosphorescence']/strength[:, None]-power)/power.max()
        result[backend] = dict(power_error=float(delta.max()),
                               wavenumber=float(grid[delta.max(axis=0).argmax()]),
                               rate_error=float(np.max(abs(value['sublevel_rates']/(strength*rate)-1.))))
    return result


if __name__ == '__main__':
    import cupy as cp

    parser = argparse.ArgumentParser(description=__doc__)
    models = cases()
    parser.add_argument('--case', action='append', choices=models)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--archive', action='store_true', help='compare stored moments without timings')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    if args.archive:
        if args.case:
            parser.error('--case applies to timings only')
        rows = list(archive())
    else:
        rows = [dict(case=name, **measure(*models[name], args.repeat)) for name in args.case or models]
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    threads = {k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    result = dict(gpu=device['name'].decode(), cupy=cp.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, cuda=cp.cuda.runtime.runtimeGetVersion(), **threads, rows=rows)
    if args.archive:
        result['sih2_sum'] = sih2_sum()
    print(json.dumps(result, indent=2, allow_nan=False))
