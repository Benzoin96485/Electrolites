"""Compare open-shell occupied sums and projections with the scalar replay.

Use one BLAS thread and one GPU. The CPU energy driver is the same in
both runs. The time for its kernel is excluded from gradient timings.
"""
import argparse
import gc
import json
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import numpy as np

from .dlpno_open_triples import _isolated_reverse, model, native, signature


def settings(on, *, blocks=False):
    flag = str(int(on or blocks))
    return dict(DLPNO_OPEN_OVERLAP=flag, DLPNO_OPEN_TRIPLES_LINKS=flag, DLPNO_OPEN_FITTED=flag,
                DLPNO_OPEN_CCSD_GROUPS=flag, DLPNO_OPEN_CCSD_SOURCES='1',
                DLPNO_OPEN_TRIPLES_SOURCES='1', DLPNO_OPEN_GROUP_SPIN='1',
                DLPNO_OPEN_CCSD_BLOCKS=str(int(blocks and on)),
                DLPNO_OPEN_CCSD_BATCH='1', DLPNO_ADJOINT_CUDA_GRAPH='1')


def measure(parent, on, level='t1', *, blocks=False):
    import cupy as cp
    with patch.dict(os.environ, **settings(on, blocks=blocks)):
        gc.collect()
        cp.cuda.get_current_stream().synchronize()
        start = time.perf_counter()
        gr = parent.nuc_grad_method(level=level, backend='cupy', ri_backend='gpu')
        g = gr.kernel()
        cp.cuda.get_current_stream().synchronize()
        elapsed = time.perf_counter()-start
    info = gr.diagnostics
    t = gr.profile['timings']
    if not np.isfinite(g).all():
        raise FloatingPointError('Nonfinite gradient')
    row = dict(updated=on, seconds=elapsed, correlation_reverse=t['correlation_reverse'],
               ccsd_replay=t['lccsd'], triples_replay=t.get('t0_prescreen', 0.)+t.get('triples', 0.),
               ccsd_setup=info['ccsd']['operator_setup_seconds'],
               ccsd_krylov=info['ccsd']['krylov_seconds'],
               ccsd_verify=info['ccsd']['verification_seconds'],
               blocks=info.get('ccsd_blocks'), sources=info.get('ccsd_sources'),
               graph=info['correlation_graph'], ccsd=info['ccsd']['operator'],
               groups=info.get('ccsd_groups'), links=info.get('triples_links'),
               fitted=info.get('fitted_blocks'),
               energy_error=info['energy_error'],
               residuals={k: info[k]['adjoint_residual'] for k in ('lmp2','ccsd','triples')
                          if k in info})
    if (bool(row['groups']) != (on or blocks) or bool(row['fitted']) != (on or blocks)
            or bool(row['blocks']) != (on and blocks)
            or (level == 't1' and bool(row['links']) != (on or blocks))):
        raise RuntimeError('Unexpected replay settings')
    return g, row


def compare(case, repeat, *, fd=False, blocks=False):
    d, v = model(case)
    print(case, 'parent', d.e['tot'], len(d.sot), flush=True)
    g, _ = measure(d, True, blocks=blocks)
    result = dict(case=case, atoms=d.mol.natm, spatial_pairs=len(d.pl), strong=int(sum(d.strong)),
                  spin_triples=len(d.sot), energy=d.e['tot'], gradient=g, direction=v,
                  timings=[], medians={})
    for rep in range(repeat):
        for on in ((False, True) if rep % 2 == 0 else (True, False)):
            actual, row = measure(d, on, blocks=blocks)
            row['max_change'] = np.max(abs(g-actual))
            if row['max_change'] > 2e-9:
                raise RuntimeError(f'Gradient mismatch {row["max_change"]}')
            result['timings'].append(row)
            print('gradient', case, rep, on, row['seconds'], row['correlation_reverse'],
                  row['ccsd_setup'], row['max_change'], flush=True)
    for on, label in [(False, 'previous'), (True, 'updated')]:
        rows = [r for r in result['timings'] if r['updated'] == on]
        result['medians'][label] = {k: median(r[k] for r in rows)
                                    for k in ('seconds', 'correlation_reverse', 'ccsd_replay',
                                              'triples_replay', 'ccsd_setup', 'ccsd_krylov',
                                              'ccsd_verify')}
        if blocks:
            continue
        with patch.dict(os.environ, **settings(on)):
            gc.collect()
            reverse = _isolated_reverse(d, True, True, repeat=repeat)
        result.setdefault('isolated_reverse', {})[label] = reverse
        print('isolated', case, label, reverse, flush=True)
    if fd:
        gcc, _ = measure(d, True, 'ccsd', blocks=blocks)
        g0, _ = measure(d, True, 't0', blocks=blocks)
        result['ccsd_gradient'] = gcc
        result['t0_gradient'] = g0
        h = 1e-4
        displaced = [_displaced(case, d, step) for step in (h, -h)]
        result['fd'] = differences(result, h, *displaced)
    return result


def _displaced(case, center, step, component=None):
    p, _ = model(case, step, component=component)
    if signature(p) != signature(center) or p._benchmark_passes != center._benchmark_passes:
        raise RuntimeError(f'{case} branch changed at {step} for {component or "projection"}')
    return dict(energy=p.e['tot'], triples=p.e['t'], iterative=p.e['t']-p.e['t0'])


def _derivatives(row):
    g = np.asarray(row['gradient'])
    return dict(energy=g, triples=g-row['ccsd_gradient'], iterative=g-row['t0_gradient'])


def cartesian_check(row):
    """Rebuild every displaced energy on the CPU using saved GPU gradients."""
    case = row['case']
    center, _ = model(case)
    if abs(center.e['tot']-row['energy']) > 1e-11:
        raise RuntimeError('Saved and recomputed reference energies differ')
    h = row['fd']['step']
    shape = (center.mol.natm, 3)
    displaced = {k: np.empty((2, *shape)) for k in ('energy', 'triples', 'iterative')}
    for atom, axis in np.ndindex(shape):
        for sign, step in enumerate((h, -h)):
            values = _displaced(case, center, step, component=(atom, axis))
            for key, value in values.items():
                displaced[key][sign, atom, axis] = value
        print(case, 'checked selections', atom, axis, flush=True)
    errors = {}
    for key, derivative in _derivatives(row).items():
        plus, minus = displaced[key]
        error = np.max(abs(derivative-(plus-minus)/(2*h)))
        if not np.isfinite(error) or error > 2.e-8:
            raise RuntimeError(f'{key} Cartesian error {error}')
        errors[key] = error
    return dict(step=h, displaced=displaced, max_abs_error=errors)


def differences(row, h, plus, minus):
    v = np.asarray(row['direction'])
    checks = {}
    for key, derivative in _derivatives(row).items():
        fd = (plus[key]-minus[key])/(2*h)
        analytical = np.vdot(derivative, v)
        error = analytical-fd
        if not np.isfinite(error) or abs(error) > 2.e-8:
            raise RuntimeError(f'{key} projection error {error}')
        checks[key] = dict(analytical=analytical, finite_difference=fd, error=error)
    return dict(step=h, plus=plus, minus=minus, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=['ch3_dz', 'ch2plus', 'ch3', 'ethyl'],
                        help="Cases for timing, defaults to ch3_dz and ethyl")
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--fd', action='store_true')
    parser.add_argument('--ccsd-blocks', action='store_true',
                        help='Keep earlier reverse optimizations on and compare CCSD blocks')
    parser.add_argument('--cartesian-from', type=Path,
                        help="Check one case from a previous --fd file on CPU, defaults to ch3_dz")
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.cartesian_from:
        cases = args.cases or ['ch3_dz']
        if len(cases) != 1 or 'ch2plus' in cases:
            parser.error('Specify one ROHF radical for the Cartesian check')
        if args.output and args.output.resolve() == args.cartesian_from.resolve():
            parser.error('Use a separate output file for the Cartesian check')
        data = json.loads(args.cartesian_from.read_text())
        row = next((r for r in data['cases'] if r['case'] == cases[0]), None)
        if row is None or 'fd' not in row:
            parser.error('The input must contain a --fd result for the selected case')
        check = dict(case=cases[0], **cartesian_check(row))
        print(check['max_abs_error'], flush=True)
        if args.output:
            args.output.write_text(json.dumps(check, indent=2, default=native, allow_nan=False)+'\n')
        return
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    import cupy as cp
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode()
    data = dict(job=os.environ.get('SLURM_JOB_ID'), device=device, cases=[],
                ccsd_blocks=args.ccsd_blocks)
    for case in args.cases or ['ch3_dz', 'ethyl']:
        row = compare(case, args.repeat, fd=args.fd, blocks=args.ccsd_blocks)
        print(case, row['medians'], row.get('fd', {}).get('checks'), flush=True)
        data['cases'].append(row)
        if args.output:
            args.output.write_text(json.dumps(data, indent=2, default=native, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
