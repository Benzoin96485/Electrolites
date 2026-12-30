"""Independent excited-to-excited EE-ADC(2) checks and timings.

python -m benchmarks.adc_esa
python -m benchmarks.adc_esa --gpu --adcc
python -m benchmarks.adc_esa --gpu --timing --repeat 3
"""
import argparse
import json
from itertools import combinations
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from electrolites import adc_ops
from .adc_df import ao_fit
from .adc_ops import direct, real_space, reference, solver
from .radc_cvs import _highest_weight, external_states
from .uadc_xas import determinants

ORIGIN = (.45, -.38, 1.35)


def ordered(mf, pairs, nroots=4, *, core=(), frozen=(), fit=False, correlate_core=False,
            include_double_core=False):
    """Independent determinants, with spin projection for a restricted reference."""
    uhf = mf.to_uhf()
    if core:
        holes = core, core
    else:
        holes = tuple(tuple(np.flatnonzero(occ)) for occ in uhf.mo_occ)
        correlate_core = include_double_core = True
    return determinants(uhf, holes, nroots=nroots, correlate_core=correlate_core,
                        include_double_core=include_double_core, frozen=(frozen, frozen),
                        spin_basis=_highest_weight if mf.mo_occ.ndim == 1 else None,
                        ao_eri=ao_fit(mf.mol) if fit else None, state_pairs=pairs)


def errors(result, expected):
    """One phase per pair, shared by every signed operator and its density."""
    d = result['transition_density']
    phase = np.sign((d*expected['transition_density']).sum(axis=(1, 2)))
    phase[phase == 0.] = 1.
    signed = ('transition_density', 'dipole', 'velocity', 'angular_momentum',
              'quadrupole_length', 'quadrupole_velocity')
    out = {}
    for key, x in expected.items():
        if key in signed:
            x = x*phase.reshape((-1,)+(1,)*(x.ndim-1))
        out[key] = float(abs(result[key]-x).max())
    return out


def determinant_errors(mf, result, **options):
    i, j = result['initial'], result['final']
    ref = ordered(mf, list(zip(i, j)), len(result['root_energy']), **options)
    energy = ref.energy[j]-ref.energy[i]
    dm = ref.state_pairs.sum(axis=0)
    expected = direct(mf.mol, energy, dm, result['origin'])
    expected.update(transition_density=dm, root_energy=ref.energy)
    unlinked = abs(ref.state_pairs-ref.unsubtracted).max()
    return errors(result, expected), float(unlinked)


def adcc_lines(mf, nroots, origin, fit=False):
    """Run adcc's independent state-to-state routine, preserving both gauges."""
    import adcc
    states = external_states(mf, 0, nroots, ao_fit(mf.mol) if fit else None)
    origin = tuple(map(float, origin))
    records = []
    for i in range(nroots-1):
        view = adcc.State2States(states, initial=i)
        dm = np.array([sum(block.to_ndarray() for block in x.to_ao_basis())
                       for x in view.transition_dm])
        records.append(dict(energy=view.excitation_energy, transition_density=dm,
                            f_length=view.oscillator_strength,
                            f_velocity=view.oscillator_strength_velocity,
                            R_length=view.rotatory_strength_length(origin),
                            R_velocity=view.rotatory_strength,
                            dipole=-view.transition_dipole_moment,
                            velocity=view.transition_dipole_moment_velocity,
                            angular_momentum=2*view.transition_magnetic_dipole_moment(origin)))
    # Each adcc view is ordered by final root, starting just above i.
    out = {k: np.concatenate([row[k] for row in records]) for k in records[0]}
    order = np.argsort(out['energy'], kind='stable')
    return dict(root_energy=states.excitation_energy, **{k: v[order] for k, v in out.items()})


def controls(gpu, adcc):
    nroots = 4
    for charge in (0, 1):
        mf = reference(charge)
        for core in ([(), (0, 1)] if gpu else [()]):
            frozen = tuple(range(2, 7) if core else range(5))
            for fit in ([False, True] if gpu else [False]):
                opts = dict(frozen=frozen, core=core, fit=fit)
                a = solver(mf, nroots=nroots, gpu=gpu, **opts)
                x = adc_ops.transient(a, 'all', semiclassical=True, return_density=True,
                                      origin=ORIGIN)
                delta, raw = determinant_errors(mf, x, **opts)
                grid = real_space(mf.mol, x['energy'][0], x['transition_density'][0], x['origin'])
                gr = {k: float(abs(x[k][0]-v)) for k, v in grid.items()}
                yield dict(source='determinants', charge=charge, **opts, pairs=len(x['energy']),
                           backend=x['backend'], errors=delta, subtraction=raw, grid=gr)
        if adcc:
            import adcc as external
            for basis in ('sto-3g', 'cc-pvdz'):
                mf = reference(charge, basis)
                for fit in ([False, True] if gpu else [False]):
                    a = solver(mf, nroots=nroots, gpu=gpu, fit=fit)
                    x = adc_ops.transient(a, 'all', return_density=True, origin=ORIGIN)
                    ref = adcc_lines(mf, nroots, x['origin'], fit)
                    yield dict(source='adcc', version=external.__version__, charge=charge,
                               basis=basis, fit=fit, pairs=len(x['energy']), backend=x['backend'],
                               errors=errors(x, ref))


def long_wave(charge):
    """Tiny CVS spacing. Compare the stable and raw Fourier forms to direct currents."""
    from pyscf.data.nist import ALPHA
    from pyscf.dft.LebedevGrid import MakeAngularGrid
    from pyscf.gto.ft_ao import ft_aopair
    from electrolites import ops

    mf = reference(charge)
    ref = ordered(mf, [(2, 3)], core=(0, 1), frozen=tuple(range(2, 7)))
    dm = ref.state_pairs[:, 0].sum(axis=0)
    gap = ref.energy[3]-ref.energy[2]
    k = ALPHA*gap
    _, df = ops._plane_wave(mf.mol, np.array([gap]), lambda i: dm.T, 110, np, circular=True)
    grid = MakeAngularGrid(110)
    n = np.ascontiguousarray(grid[:, :3])
    integrals = ft_aopair(mf.mol, k*n, intor='GTO_ft_pxp', comp=3)
    wave = (integrals.reshape(3, len(n), -1) @ dm.T.ravel()).T
    raw = 2*(n*np.cross(wave.real, wave.imag)).sum(axis=1) @ grid[:, 3]/(gap*k*k)
    current = [real_space(mf.mol, gap, dm, np.array(ORIGIN), level=level)['R_semiclassical']
               for level in (4, 5, 6)]
    return dict(charge=charge, energy=gap, direct_fourier=3*raw/(4*k),
                interpolated=3*df[0]/(4*k), grids_4_to_6=current)


def timing(charge, basis, gpu, nroots, repeat):
    """Include public validation, all requested contractions and device transfers."""
    if gpu:
        import cupy as cp

    def now():
        if gpu:
            cp.cuda.get_current_stream().synchronize()
        return perf_counter()

    mf = reference(charge, basis)
    start = now()
    parent = solver(mf, nroots=nroots, gpu=gpu)
    solved = now()
    times = []
    for _ in range(repeat+1):
        t = now()
        result = adc_ops.transient(parent, 'all', return_density=True)
        times.append(now()-t)
    record = dict(charge=charge, basis=basis, nao=mf.mol.nao, nroots=nroots,
                  backend=result['backend'], pairs=len(result['energy']), repeat=repeat,
                  solve_s=solved-start, first_s=times[0], median_s=float(np.median(times[1:])))
    return result, record


def density_timing(basis, nroots, repeat):
    """Same converged roots and amplitudes on both devices, density kernel only."""
    import cupy as cp
    from electrolites import _adc_esa

    mf = reference(0, basis)
    a = solver(mf, nroots=nroots, gpu=True)
    es = a._adc_es
    cpu = SimpleNamespace(mol=es.mol, mo_coeff=es.mo_coeff, _nocc=es._nocc, _nvir=es._nvir,
                          t1=[cp.asnumpy(es.t1[0])], t2=[cp.asnumpy(es.t2[0])])
    vectors = es.U.T.copy()
    pairs = list(combinations(range(nroots), 2))
    values, medians = [], []
    for backend, obj in [(np, cpu), (cp, es)]:
        durations = []
        for _ in range(repeat+1):
            cp.cuda.get_current_stream().synchronize()
            t = perf_counter()
            dm = _adc_esa.densities(obj, backend, True, vectors, pairs)
            cp.cuda.get_current_stream().synchronize()
            durations.append(perf_counter()-t)
        medians.append(float(np.median(durations[1:])))
        values.append(cp.asnumpy(dm))
    return dict(basis=basis, nao=mf.mol.nao, nroots=nroots, pairs=len(pairs),
                cpu_s=medians[0], gpu_s=medians[1], max_error=float(abs(values[0]-values[1]).max()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adcc', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--timing', action='store_true')
    parser.add_argument('--density-timing', action='store_true')
    parser.add_argument('--long-wave', action='store_true')
    parser.add_argument('--nroots', type=int, default=6)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--basis', nargs='+', default=['sto-3g', 'cc-pvdz'])
    args = parser.parse_args()
    if args.nroots < 2 or args.repeat < 1:
        parser.error('need at least two roots and one timed repetition')

    def emit(record):
        print(json.dumps(record, allow_nan=False), flush=True)

    if args.long_wave:
        for charge in (0, 1):
            answer = long_wave(charge)
            emit(answer)
            if abs(answer['interpolated']-answer['grids_4_to_6'][-1]) > 1.e-10:
                raise AssertionError('small-k current discrepancy')
    elif args.density_timing:
        for name in args.basis:
            emit(density_timing(name, args.nroots, args.repeat))
    elif args.timing:
        for name in args.basis:
            for charge in (0, 1):
                cpu, stats = timing(charge, name, False, args.nroots, args.repeat)
                emit(stats)
                if args.gpu:
                    gpu, stats = timing(charge, name, True, args.nroots, args.repeat)
                    stats['errors'] = errors(gpu, {k: cpu[k] for k in (
                        'energy', 'transition_density', 'f_length', 'f_velocity',
                        'R_length', 'R_velocity')})
                    emit(stats)
    else:
        for record in controls(args.gpu, args.adcc):
            emit(record)
            if max(record['errors'].values()) > 1.e-6 or max(
                    record.get('grid', {}).values(), default=0.) > 1.e-7:
                raise AssertionError('external reference discrepancy')
