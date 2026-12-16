"""Small numerical controls for the high-spin triples pullback.

Run from the project root with python -m benchmarks.dlpno_open_triples.
All probes use fixed input geometries.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import numpy as np
from pyscf import gto, mcscf, scf

from benchmarks.dlpno_open_gradient_check import TIGHT, native
from benchmarks.dlpno_open_local import (CPUUDLPNO, _hydrogen_chain, _solve_with_pivots,
                                         driver, signature)
from benchmarks.dlpno_open_spatial import displacement

METHYL = 'C 0 0 0; H .10 .17 1.078; H .9 .02 -.6; H -.94 -.09 -.49'
ETHYL = ('C 0 0 0; C 1.494 .03 -.01; H -.34 .19 1.018; H -.39 .812 -.626; '
         'H -.35 -1.019 -.30; H 2.045 .95 .168; H 2.030 -.867 -.282')
FULL = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0.,
            T_CUT_PAIRS=0., T_CUT_DO_IJ=-1., T_CUT_PRE=0., T_CUT_PAIRS_MP2=0.,
            MIN_PNOS=10000, T_CUT_DO_UV=-1., T_CUT_TNO=0., T_CUT_TNO_PRE=0.,
            T_CUT_DO_TRIPLES=0., T_CUT_DO_TRIPLES_PRE=0., T_CUT_MKN_TRIPLES=0.,
            T_CUT_MKN_TRIPLES_PRE=0., T_CUT_TRIPLES_WEAK=0., F_CUT_T=0.,
            MIN_TNOS=10000, TRIPLES_MAX_WEAK_PAIRS=3, F_CUT=0., T_CUT_DO_PRE=0.)


def _rohf(mol):
    mf = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=200)
    if not mf.converged or np.any(np.diff(mf.mo_occ) > 0):
        raise RuntimeError('Expected converged ROHF with occupied orbitals first')
    return mf


def _local(mf, **options):
    return CPUUDLPNO(mf, reference='rohf', triples='t1', integral_backend='local',
                      local_screening_options={}, lmo_cut=1e-5, pao_cut=1e-5,
                      dipole_tail_options=dict(order=6, theta=.25, leaf_width=4.),
                      verbose=0, **TIGHT, **options)


def _valence_fci(mf, core=0):
    mol = mf.mol
    n = mol.nao-core
    ne = tuple(v-core for v in mol.nelec)
    ci = mcscf.CASCI(mf, n, ne)
    ci.canonicalization = False
    ci.fcisolver.conv_tol = 1e-12
    ci.fcisolver.max_cycle = 220
    ci.kernel()
    spin2 = ci.fcisolver.spin_square(ci.ci, n, ne)[0]
    if not ci.converged or not np.isfinite(spin2) or abs(spin2-.75) > 1e-7:
        raise RuntimeError('Valence FCI did not reach the target doublet')
    return ci, spin2


def correlation_control(case, *, step=0., atom=-1, axis=0, solvers=None):
    """Valence FCI in the same STO-3G orbital space as the frozen-core CC."""
    if case == 'ch3':
        mol = gto.M(atom=METHYL, spin=1, basis='sto-3g', verbose=0)
    else:
        mol = _hydrogen_chain(int(case[1]), 0.).mol
        if case.endswith('stretched'):
            mol.set_geom_(mol.atom_coords()*1.6, unit='Bohr')
    if step:
        xyz = mol.atom_coords()
        xyz[atom, axis] += step
        mol.set_geom_(xyz, unit='Bohr')
    mf = _rohf(mol)
    core = int(case == 'ch3')
    ci, spin2 = _valence_fci(mf, core)
    n, ne = ci.ncas, ci.nelecas
    dm = ci.fcisolver.make_rdm1(ci.ci, n, ne)
    record = dict(case=case, core=core, active_nelec=ne, active_norb=n,
                  rohf_weight=float(abs(ci.ci[0, 0])**2), spin2=spin2,
                  occupations=np.linalg.eigvalsh(dm)[::-1], rohf=mf.e_tot, fci=ci.e_tot)
    if case in ('ch3', 'h7', 'h7_stretched'):
        local = _local(mf)
        # Keep the earlier pair thresholds fixed. Otherwise make_options
        # derives different prescreen thresholds from T_CUT_PAIRS.
        early = {key: local.opt[key] for key in ('T_CUT_PRE', 'T_CUT_PAIRS_MP2')}
        for method, model in [
                ('local', local),
                ('allow_weak_triples', _local(mf, TRIPLES_MAX_WEAK_PAIRS=3)),
                ('all_strong', _local(mf, T_CUT_PAIRS=0., **early)),
                ('full', CPUUDLPNO(mf, reference='rohf', triples='t1',
                                   verbose=0, **FULL, **TIGHT))]:
            if solvers is None:
                model.kernel()
            else:
                if method == 'allow_weak_triples':
                    continue
                _solve(model)
                solvers[method] = model
            if model.ncore != core:
                raise RuntimeError('Frozen cores differ')
            if method != 'full' and not np.array_equal(model.pl.pairs, local.pl.pairs):
                raise RuntimeError('Pair prescreen changed in the strength control')
            record[method] = dict(total=model.e['tot'], triples=model.e['t'],
                                  spatial_pairs=len(model.pl), spin_triples=len(model.sot),
                                  strong=int(np.sum(model.strong)),
                                  energy_minus_fci=model.e['tot']-ci.e_tot)
        record['local_minus_full'] = record['local']['total']-record['full']['total']
    return record


def hydrogen_gradient_control(case):
    """Compare H7 gradients and recheck the terminal and worst components by FD."""
    center = {}
    correlation_control(case, solvers=center)
    gradients = {key: d.nuc_grad_method().kernel() for key, d in center.items()}
    return _check_hydrogen(case, center, gradients)


def _check_hydrogen(case, center, gradients):
    h = 1e-4

    def selections(d):
        return (tuple(map(tuple, d.pl.pairs)), tuple(d.strong),
                tuple(x.shape[1] for x in d.Xpno), tuple(d.tno_scale), d._benchmark_passes)

    def displaced(step, atom, axis):
        solvers = {}
        values = correlation_control(case, step=step, atom=atom, axis=axis, solvers=solvers)
        for name, d in solvers.items():
            if selections(d) != selections(center[name]) or (
                    name != 'full' and signature(d) != signature(center[name])):
                raise RuntimeError(f'{case} {name} branch changed across displacement')
        return dict(fci=values['fci'], **{name: values[name]['total'] for name in solvers})

    def component(atom, axis):
        plus, minus = displaced(h, atom, axis), displaced(-h, atom, axis)
        fd = {key: (plus[key]-minus[key])/(2*h) for key in plus}
        errors = {key: g[atom, axis]-fd[key] for key, g in gradients.items()}
        if any(not np.isfinite(x) or abs(x) > 2e-8 for x in errors.values()):
            raise RuntimeError(f'{case} derivative errors at {atom}, {axis} {errors}')
        return dict(atom=atom, axis=axis, plus=plus, minus=minus, finite_difference=fd, errors=errors)

    mol = center['local'].mol
    terminal = component(mol.natm-1, 0)
    energies = np.empty((2, mol.natm, 3))
    for sign, atom, axis in np.ndindex(energies.shape):
        if atom == mol.natm-1 and axis == 0:
            energies[sign, atom, axis] = terminal[('plus', 'minus')[sign]]['fci']
            continue
        xyz = mol.atom_coords()
        xyz[atom, axis] += (h, -h)[sign]
        displaced_mol = mol.copy().set_geom_(xyz, unit='Bohr')
        ci, _ = _valence_fci(_rohf(displaced_mol))
        energies[sign, atom, axis] = ci.e_tot
    ref = (energies[0]-energies[1])/(2*h)
    deviation = {key: np.max(abs(g-ref)) for key, g in gradients.items()}
    worst = np.unravel_index(np.argmax(abs(gradients['local']-ref)), ref.shape)
    return dict(case=case, step=h, gradients=gradients, terminal=terminal, worst=component(*worst),
                fci_energies=energies, fci_gradient=ref, max_error_vs_fci=deviation)


def model(case, step=0., *, component=None):
    if case == 'ch2plus':
        if component is not None:
            raise ValueError('The QRO driver only displaces the first hydrogen along z')
        d = driver(dz=step)
        direction = np.zeros((3, 3))
        direction[1, 2] = 1.
    else:
        basis = '6-31g' if case == 'ch3_dz' else 'sto-3g'
        mol = gto.M(atom=ETHYL if case == 'ethyl' else METHYL, spin=1, basis=basis, verbose=0)
        if component is None:
            direction = displacement(mol.natm, seed=472)
        else:
            direction = np.zeros((mol.natm, 3))
            direction[component] = 1.
        if step:
            mol.set_geom_(mol.atom_coords()+step*direction, unit='Bohr')
        # In 6-31G the default minimum of nine cuts a five-dimensional
        # numerical nullspace in the prescreen. Choose by occupation here.
        options = dict(MIN_TNOS=1) if case == 'ch3_dz' else {}
        if case == 'ethyl':
            # The default Boys seed can switch stationary branches at +h.
            options['ensure_minimum'] = True
        d = _local(_rohf(mol), **options)
    _solve(d)
    return d, direction


def _solve(d):
    # The last set of TNOs alone cannot detect changes in earlier passes.
    transform = d.tno_transform
    passes = []

    def record(cut):
        transform(cut)
        passes.append(tuple((tuple(ijk), tuple(d.pao[q]), tuple(d.ribfs[q]),
                             d.Xpno[q].shape[1]) for ijk, q in zip(d.trip, d.tp)))

    with patch.object(d, 'tno_transform', record):
        _solve_with_pivots(d)
    d._benchmark_passes = passes


def _timed_gradient(d, level, gpu, batched):
    def sync():
        if gpu:
            import cupy as cp
            cp.cuda.get_current_stream().synchronize()

    with patch.dict(os.environ, DLPNO_OPEN_TRIPLES_SOURCES=str(int(batched)),
                    DLPNO_ADJOINT_CUDA_GRAPH='1'):
        sync()
        start = time.perf_counter()
        method = d.nuc_grad_method(level=level, backend='cupy' if gpu else 'numpy',
                                   ri_backend='gpu' if gpu else 'cpu')
        g = method.kernel()
        sync()
        elapsed = time.perf_counter()-start
    diag = method.diagnostics
    t = method.profile['timings']
    return g, dict(batched=batched, seconds=elapsed, correlation_reverse=t['correlation_reverse'],
                   triples_forward=t.get('t0_prescreen', 0.)+t.get('triples', 0.),
                   sources=diag.get('triples_sources'), energy_error=diag['energy_error'],
                   triples_residual=diag.get('triples', {}).get('adjoint_residual'))


def _isolated_reverse(d, gpu, batched, *, repeat=1):
    """Time one VJP of the triples correction up to the pre-triples inputs.

    Stop at all earlier records and any new primitive leaves. This includes
    the triples lambda solve, TNO and RI paths, with no CCSD lambda solve.
    """
    from electrolites.dlpno import reverse as ad

    with patch.dict(os.environ, DLPNO_OPEN_TRIPLES_SOURCES=str(int(batched)),
                    DLPNO_ADJOINT_CUDA_GRAPH='1'):
        method = d.nuc_grad_method(backend='cupy' if gpu else 'numpy',
                                   ri_backend='gpu' if gpu else 'cpu')
        state = method._response(d, 't1')
        original = state.triples_sparsity
        marker = []

        def start(prescreen):
            if prescreen:
                marker.append(ad.Variable(np.array(0.))._record.id)
            return original(prescreen)

        with patch.object(state, 'triples_sparsity', start):
            state.total_energy()
        energy = state.e['t']
        todo, seen, boundary = [energy._record], set(), []
        while todo:
            node = todo.pop()
            if node in seen or not node.tracked:
                continue
            seen.add(node)
            if node.id < marker[0] or not node.parents:
                boundary.append(ad.Variable._from_record(node))
            else:
                todo.extend(node.parents)
        linear = ad.Linearization([energy], boundary)
        times = []
        for _ in range(repeat):
            t = time.perf_counter()
            bars = linear([np.ones_like(energy.v)])
            times.append(time.perf_counter()-t)
            if not all(np.isfinite(bar).all() for bar in bars):
                raise FloatingPointError('Nonfinite triples source')
            del bars
        if state.diagnostics['ccsd']['lambda_solves']:
            raise RuntimeError('Isolated VJP crossed the CCSD boundary')
        return dict(seconds=median(times), samples=times, **linear.statistics)


def check(case, gpu):
    d, v = model(case)
    h = 1e-4
    plus, _ = model(case, h)
    minus, _ = model(case, -h)
    if any(signature(p) != signature(d) or p._benchmark_passes != d._benchmark_passes
           for p in (plus, minus)):
        raise RuntimeError('Discrete selections changed across the central difference')
    ref, _ = _timed_gradient(d, 't1', gpu, False)
    g, report = _timed_gradient(d, 't1', gpu, True)
    ccsd, _ = _timed_gradient(d, 'ccsd', gpu, True)
    t0, _ = _timed_gradient(d, 't0', gpu, True)
    change = float(np.max(abs(g-ref)))
    if not np.isfinite(change) or change > 2e-9:
        raise RuntimeError(f'Full gradient changed by {change:.3e}')

    def components(m):
        return dict(total=m.e['tot'], triples=m.e['t'], iterative=m.e['t']-m.e['t0'])

    ep, em = components(plus), components(minus)
    rows = {}
    for name, derivative in [('total', g), ('triples', g-ccsd), ('iterative', g-t0)]:
        fd = (ep[name]-em[name])/(2*h)
        value = float(np.sum(v*derivative))
        rows[name] = dict(plus=ep[name], minus=em[name], analytical=value,
                          finite_difference=fd, error=value-fd)
        if not np.isfinite(value-fd) or abs(value-fd) > 2.e-8:
            raise RuntimeError(f'{name} derivative failed by {value-fd:.3e}')
    return dict(case=case, gpu=gpu, gradient=g, direction=v, step=h, report=report,
                min_tnos=d.opt['MIN_TNOS'],
                tno_ranks=[[row[-1] for row in rows] for rows in d._benchmark_passes],
                max_change=change, translation_max=np.max(abs(g.sum(0))), checks=rows)


def compare(case, gpu, repeat):
    d, _ = model(case)
    ref, _ = _timed_gradient(d, 't1', gpu, True)
    results = []
    for rep in range(repeat):
        for batched in ((False, True) if rep % 2 == 0 else (True, False)):
            grad, row = _timed_gradient(d, 't1', gpu, batched)
            row['max_change'] = np.max(abs(grad-ref))
            if not np.isfinite(row['max_change']) or row['max_change'] > 2e-9:
                raise RuntimeError('Gradient changed across timed runs')
            row['isolated_reverse'] = _isolated_reverse(d, gpu, batched)
            results.append(row)
    times = {}
    for name, batched in [('original', False), ('batched', True)]:
        rows = [row for row in results if row['batched'] == batched]
        times[name] = {key: median(r[key] for r in rows)
                       for key in ('seconds', 'correlation_reverse', 'triples_forward')}
        times[name]['isolated_reverse'] = median(r['isolated_reverse']['seconds'] for r in rows)
    return dict(case=case, gpu=gpu, spin_triples=len(d.sot), rows=results, medians=times)


def compare_source_devices(case, repeat):
    """Hold the rest of the one-GPU gradient fixed and vary only W, V and D."""
    from electrolites.dlpno import open_triples_sources as sources
    original = sources.triples_sources

    def host(state, save):
        # Each reverse closure captures the array module at creation.
        with patch.object(state, 'backend', 'numpy'):
            return original(state, save)

    d, _ = model(case)
    reference, _ = _timed_gradient(d, 't1', True, True)
    rows = []
    for rep in range(repeat):
        for backend in (('numpy', 'cupy') if rep % 2 == 0 else ('cupy', 'numpy')):
            with patch.object(sources, 'triples_sources', host if backend == 'numpy' else original):
                g, row = _timed_gradient(d, 't1', True, True)
            info = row['sources']
            change = np.max(abs(g-reference))
            if (not np.isfinite(change) or change > 2e-9 or info['backend'] != backend
                    or not info['reverse_tiles'] or info['scalar_spin_triples']):
                raise RuntimeError('Unexpected triples source backend or gradient mismatch')
            rows.append(dict(backend=backend, max_change=change, seconds=row['seconds'],
                             forward=info['forward_seconds'], reverse=info['reverse_seconds']))
    times = {backend: {k: median(r[k] for r in rows if r['backend'] == backend)
                       for k in ('seconds', 'forward', 'reverse')}
             for backend in ('numpy', 'cupy')}
    return dict(case=case, rows=rows, medians=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=['ch3', 'ch2plus'],
                        choices=['ch3', 'ch3_dz', 'ch2plus', 'ethyl'])
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--source-devices', type=int, default=0, metavar='REPEATS',
                        help='Alternate NumPy and CuPy source tiles in the same GPU gradient.')
    parser.add_argument('--fd', action='store_true')
    parser.add_argument('--control', action='store_true')
    parser.add_argument('--hydrogen-gradient', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.repeat, args.source_devices) < 0 or not (
            args.repeat or args.fd or args.control or args.source_devices or args.hydrogen_gradient):
        parser.error('Choose a control, --fd, --repeat or --source-devices with a positive count')
    if args.source_devices and not args.gpu:
        parser.error('--source-devices requires --gpu')
    data = dict(job=os.environ.get('SLURM_JOB_ID'), controls=[], checks=[], timings=[],
                devices=[], hydrogen_gradients=[])
    if args.gpu:
        import cupy as cp
        data['device'] = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode()

    def record(section, row):
        data[section].append(row)
        detail = row.get('medians', row.get('checks', row.get('max_error_vs_fci', row)))
        print(section, row['case'], detail, flush=True)
        if args.output:
            args.output.write_text(json.dumps(data, indent=2, default=native)+'\n')

    if args.control:
        for name in ('ch3', 'h7', 'h7_stretched', 'h5', 'h9'):
            record('controls', correlation_control(name))
    if args.hydrogen_gradient:
        for name in ('h7', 'h7_stretched'):
            record('hydrogen_gradients', hydrogen_gradient_control(name))
    for case in args.cases:
        if args.fd:
            record('checks', check(case, args.gpu))
        if args.repeat:
            record('timings', compare(case, args.gpu, args.repeat))
        if args.source_devices:
            record('devices', compare_source_devices(case, args.source_devices))


if __name__ == '__main__':
    main()
