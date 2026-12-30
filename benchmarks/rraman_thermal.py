"""Direct oscillator sums, ORCA 7.0.0 controls and timings for thermal resonance Raman."""
import argparse
import itertools
import json
import os
from time import perf_counter

import numpy as np
from pyscf.data import nist
from scipy.special import wofz

from benchmarks import asa_ht_orca, asa_thermal, rraman
from electrolites import rraman as rr

WN = nist.HARTREE2WAVENUMBER


def example():
    """A nonorthogonal projection with noncollinear dipoles, a repeated laser and both signs."""
    return dict(frequency=np.array([635., 925.]), excited_frequency=np.array([720., 855.]),
                displacement=np.array([.58, -.43]), duschinsky=np.array([[.94, -.34], [.33, .92]]),
                transition_dipole=np.array([.67, .14, -.26]), e00=18900.,
                dipole_derivative=np.array([[.06, -.18, .22], [-.15, .05, .03]]),
                dipole_origin='excited', laser=np.array([21125., 19320., 18320., 19900., 19320.]),
                gamma=115., sigma=145., temperature=240., order=2, branches='all',
                tensor='isotropic', thermal_tol=1e-10)


def reference(options, levels=26, tail=1e-21):
    """Independent product basis, coordinate integrals and broadened KHD denominators.

    Sum an initial-state rectangle directly, omitting invalid final levels.
    The finite intermediate basis has 'levels' functions per excited mode.
    """
    f = np.asarray(options['frequency'])
    n = len(f)
    if n not in (1, 2) or options['branches'] != 'all':
        raise ValueError("reference expects one or two modes and branches='all'")
    fe = np.asarray(options.get('excited_frequency', f))
    j = np.asarray(options.get('duschinsky', np.eye(n)))
    k = np.asarray(options['displacement'])
    mu = np.asarray(options['transition_dipole'])
    slope = options.get('dipole_derivative')
    if slope is None:
        slope = np.zeros((n, 3))
    center = k if options.get('dipole_origin') == 'excited' else 0.
    kt = nist.BOLTZMANN*WN*options['temperature']/nist.HARTREE2J
    initial, weights = asa_thermal._initial(f, kt, tail)
    changes = np.array([d for d in itertools.product(range(-2, 3), repeat=n)
                        if sum(map(abs, d)) <= options['order'] and np.dot(f, d) != 0.])
    final = initial[:, None, :]+changes
    valid = np.all(final >= 0, axis=-1)
    needed = np.unique(np.vstack((initial, final[valid])), axis=0)
    lookup = {tuple(level): i for i, level in enumerate(needed)}
    excited = np.indices((levels,)*n).reshape(n, -1).T
    moments = asa_thermal._quadrature(f, fe, k, j, needed, excited, (mu, slope, center))
    laser = np.atleast_1d(options['laser'])
    gamma, sigma = options['gamma'], options['sigma']
    energy = options['e00']+excited @ fe
    weighted = np.zeros((len(laser), len(initial), len(changes), 3, 3), complex)
    for i, (level, p) in enumerate(zip(initial, weights)):
        gap = energy-level @ f-laser[:, None]
        if sigma:
            poles = (1j*WN*np.sqrt(np.pi/2)/sigma)*wofz((1j*gamma-gap)/(np.sqrt(2.)*sigma))
        else:
            poles = WN/(gap-1j*gamma)
        incident = moments[lookup[tuple(level)]]
        outgoing = moments[[lookup[tuple(v)] for v in final[i, valid[i]]]]
        tensor = np.einsum('lv,fva,vb->lfab', poles, outgoing, incident, optimize=True)
        weighted[:, i][:, valid[i]] = np.sqrt(p)*tensor
    vectors = asa_thermal._polarizations(weighted.reshape(len(laser), -1, 3, 3), options['tensor'])
    power = (12*abs(vectors)**2).sum(axis=-1).reshape(weighted.shape[:3]).sum(axis=1)
    intensity = power*(np.maximum(laser[:, None]-changes @ f, 0.)/WN)**4
    return dict(initial=initial, changes=changes, weighted=weighted, activity=power, intensity=intensity)


def align(data, result):
    """Map independent initial occupations onto each production base/line pair."""
    labels = {tuple(v): i for i, v in enumerate(data['changes'])}
    states = {tuple(v): i for i, v in enumerate(data['initial'])}
    changes = result['quanta_change']
    indices = [labels[tuple(d)] for d in changes]
    tensors = np.zeros_like(result['weighted_polarizability'])
    for j, d in enumerate(changes):
        for i, state in enumerate(result['base_quanta']-np.minimum(d, 0)):
            if tuple(state) in states:
                tensors[:, i, j] = data['weighted'][:, states[tuple(state)], indices[j]]
    return dict(activity=data['activity'][:, indices], intensity=data['intensity'][:, indices],
                weighted_polarizability=tensors)


def relative(a, b):
    return float(abs(a-b).max()/abs(b).max())


def direct(options, backend):
    result = rr.spectrum(**options, resolve=True, backend=backend)
    coarse = align(reference(options, levels=18), result)
    fine = align(reference(options, levels=28), result)
    stats = dict(backend=backend, levels=len(result['population']), lines=len(result['band']),
                 omitted=result['omitted_population'], points=result['quadrature_points'])
    for key, target in fine.items():
        stats[key] = relative(result[key], target)
        stats['truncation_'+key] = relative(coarse[key], target)
    y = fine['activity']
    stats['per_line'] = float((abs(result['activity']-y).max(axis=0)/y.max(axis=0)).max())
    tighter = rr.spectrum(**dict(options, thermal_tol=1.e-13), backend=backend)
    stats.update(tight_levels=len(tighter['population']), tight_omitted=tighter['omitted_population'],
                 tight_activity=relative(tighter['activity'], y),
                 tight_per_line=float((abs(tighter['activity']-y).max(axis=0)/y.max(axis=0)).max()))
    return stats


def ht_input(row):
    kw = asa_ht_orca._options(row, row)
    kw.pop('dipole')
    kw.update(transition_dipole=kw.pop('direction'), laser=row['laser'], gamma=row['gamma'], sigma=0.)
    return kw


def archive(backend):
    """Report shape and scale directly against the two order-resolved ORCA channels."""
    for name, row in json.loads(asa_ht_orca.DATA.read_text())['cases'].items():
        if 'failure' in row:
            yield dict(case=name, failure=row['failure'])
            continue
        kw = ht_input(row)
        entry = dict(case=name)
        for tensor in ('symmetric', 'isotropic'):
            result = rr.spectrum(**kw, tensor=tensor, backend=backend)
            entry[tensor] = asa_ht_orca._errors(row, result['activity'])
        yield entry


def td_surface(name, *, gpu, backend, origin='ground', step=.01):
    """Use the electronic transition at a ground minimum with either choice of surface."""
    rows = json.loads(rraman.DATA.read_text())['cases']
    row = rows[name]
    mol, h, mass = rraman.inputs(row)
    surface = {}
    if 'es' in row:
        excited, he, _ = rraman.inputs(row['es'])
        surface.update(excited_mol=excited, excited_hessian=he, adiabatic_energy=row['adiabatic_cm']/WN)
        # The same ground-state water geometry is used in both controls.
        assert row['bohr'] == rows['h2o']['bohr']
        td = rraman.td_driver(rows['h2o'], mol, gpu=gpu)
    else:
        td = rraman.td_driver(row, mol, gpu=gpu)
    return rr.resonance_raman(td, state=row.get('state', 1), hessian=h, mass=mass, ht_step=step,
                             dipole_origin=origin, laser=row['laser'], gamma=row['gamma'], sigma=125.,
                             temperature=600., branches='all', resolve=True, spectral_backend=backend,
                             **surface)


def timings():
    rng = np.random.default_rng(2536)
    small = dict(frequency=[741.], displacement=[.46], e00=18100., transition_dipole=[.7, .2, .1],
                 laser=[17800., 18100., 19000.], gamma=120., sigma=0.)
    dense = dict(small, frequency=np.linspace(435., 1450., 12), displacement=rng.normal(size=12)*.24,
                 laser=np.linspace(16100., 23100., 661), gamma=90.)
    ht = dict(example(), laser=np.linspace(17200., 21300., 151))
    hot = dict(ht, dipole_derivative=None, temperature=430., gamma=100., sigma=0.)
    n = 8
    mixed = dict(dense, frequency=np.linspace(905., 1650., n), displacement=rng.normal(size=n)*.21,
                 excited_frequency=np.linspace(960., 1800., n),
                 duschinsky=np.linalg.qr(rng.normal(size=(n, n)))[0], branches='all',
                 temperature=90., laser=np.linspace(16600., 21700., 129), sigma=105.)
    return dict(tiny=small, dense=dense, hot=hot, ht=ht, mixed=mixed)


def timed(options, repeat, *, profile=False):
    import cupy as cp

    if repeat < 1:
        raise ValueError('repeat must be positive')
    if profile:
        sticks = rr.spectrum(**options)
        grid = np.linspace(-3900., 3900., 18001)

    def measure(backend):
        times = []
        for _ in range(repeat+1):
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            if profile:
                result = rr.profile(sticks, grid, gamma=4., sigma=3., intensity=True, backend=backend)
            else:
                result = rr.spectrum(**options, backend=backend)
            cp.cuda.get_current_stream().synchronize()
            times.append(perf_counter()-start)
        return result, times[0], float(np.median(times[1:]))

    cpu, first_cpu, host = measure('cpu')
    gpu, first_gpu, device = measure('gpu')
    if profile:
        errors = dict(grid=len(grid), trace=relative(gpu, cpu))
    else:
        sticks = cpu
        errors = {key: relative(gpu[key], cpu[key]) for key in ('activity', 'intensity')}
    return dict(lasers=len(sticks['laser']), lines=len(sticks['frequency']), levels=len(sticks['population']),
                modes=len(sticks['mode_frequency']), repeat=repeat, cpu_first_s=first_cpu,
                gpu_first_s=first_gpu, cpu_median_s=host, gpu_median_s=device, speedup=host/device, **errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--archive', action='store_true')
    parser.add_argument('--electronic', action='store_true')
    parser.add_argument('--gpu', action='store_true', help='CUDA for the electronic reference')
    parser.add_argument('--time', action='store_true')
    parser.add_argument('--repeat', type=int, default=5)
    args = parser.parse_args()

    def emit(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    if args.archive:
        for row in archive(args.backend):
            emit(row)
    if args.electronic:
        for name, origin in [('h2', 'ground'), ('h2o', 'excited'), ('mixj', 'ground')]:
            result = td_surface(name, gpu=args.gpu, backend=args.backend, origin=origin)
            differences = {}
            if args.gpu or args.backend != 'cpu':
                ref = td_surface(name, gpu=False, backend='cpu', origin=origin)
                phase = np.sign(result['transition_dipole'] @ ref['transition_dipole'])
                delta = result['dipole_derivative']-phase*ref['dipole_derivative']
                differences = {key: relative(result[key], ref[key])
                               for key in ('weighted_polarizability', 'activity', 'intensity')}
                differences.update(derivative_absolute=float(abs(delta).max()),
                                   e00_absolute=abs(result['e00']-ref['e00']))
            emit(dict(case=name, origin=origin, backend=result['backend'],
                      spectral_backend=result['spectral_backend'], e00=result['e00'],
                      minimum_overlap=float(abs(result['ht_overlaps']).min()),
                      levels=len(result['population']), peak=float(result['activity'].max()),
                      differences_from_cpu=differences))
    if args.time:
        import cupy as cp
        emit(dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), cupy=cp.__version__,
                  threads=os.environ.get('OPENBLAS_NUM_THREADS')))
        cases = timings()
        for name, options in cases.items():
            emit(dict(case=name, **timed(options, args.repeat)))
        emit(dict(case='profile', **timed(cases['mixed'], args.repeat, profile=True)))
    if not (args.time or args.electronic or args.archive):
        for g, s in [(115., 0.), (0., 145.), (115., 145.)]:
            emit(dict(gamma=g, sigma=s, **direct(dict(example(), gamma=g, sigma=s), args.backend)))


if __name__ == '__main__':
    main()
