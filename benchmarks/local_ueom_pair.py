"""QRO and ROHF tests for spin-resolved local IP and EA pair contractions."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import pyscf
from pyscf import lib, scf

from electrolites import local_ueom as le, local_ueom_pair as pair, local_ueom_ri as ri
from electrolites.dlpno.reference_cpu import CPUUDLPNO, boys_curvature
from .local_eom_pair import _max
from .local_ueom import ATOM, AUX, UNCUT
from .local_ueom_ri import BASIS, SECTORS, SPINS, _mf


DATA = Path(__file__).parent / 'data' / 'local_ueom_pair.json'
CONTROLS = DATA.with_name('local_ueom_pair_controls.json')
MODES = ('back_transform', 'projected', 'direct')


def _solver(mf, kind='qro', *, tight=False, **options):
    if kind == 'rohf':
        mf = scf.ROHF(mf.mol).run(conv_tol=1e-12)
        if not mf.converged:
            raise RuntimeError('unconverged ROHF')
    d = CPUUDLPNO(mf, reference=kind, triples=None, auxbasis=AUX,
                  E_CONVERGENCE=1e-11 if tight else 1e-10,
                  R_CONVERGENCE=1e-10 if tight else 1e-9, **options)
    d.kernel()
    return d


def _roots(p, space):
    return p.solve_local(space, 2, method='davidson', check_full=True,
                         max_space=60, max_cycle=160)


def _measure(solver, sector, spin, mode):
    """Fresh pair or global reference, projection, two-row random actions."""
    gc.collect()
    tracemalloc.start()
    try:
        start = perf_counter()
        if mode == 'back_transform':
            ref = le.back_transform(solver, missing='zero')
            t_bytes = sum(x.nbytes for x in (*ref.cc.t1, *ref.cc.t2))
            p = ri.Problem(ref, sector)
        else:
            ref = pair.from_dlpno(solver, missing='zero')
            t_bytes = ref.amplitude_bytes
            p = pair.Problem(ref, sector, mode=mode)
        space = ref.local_space(spin, sector=sector)
        p.prepare(space)
        setup = perf_counter()-start
        keep, peak = tracemalloc.get_traced_memory()
        x = np.random.default_rng(733).normal(size=(2, space.size))
        y = np.stack([p.action(space, x, left=side) for side in (False, True)])
        total = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    elapsed = []
    for _ in range(1 if mode == 'direct' else 5):
        start = perf_counter()
        for side in (False, True):
            p.action(space, x, left=side)
        elapsed.append(perf_counter()-start)
    ao = getattr(ref.cc._scf, '_eri', None)
    m = dict(setup_s=round(setup, 5), setup_peak=peak, setup_retained=keep,
             peak_with_actions=total, left_right_s=round(float(np.median(elapsed)), 6),
             action=p.action_bytes, amplitudes=t_bytes, ao_eri=getattr(ao, 'nbytes', 0))
    if mode != 'back_transform':
        m['frames'] = ref.frame_bytes
    return ref, space, p, y, m


def case(n, solver, sector, spin):
    out = dict(waters=n-1, sector=sector, spin=spin)
    for mode in MODES:
        ref, space, p, y, m = _measure(solver, sector, spin, mode)
        if mode == 'back_transform':
            answer = y
            diag = p.diagonal(space)
            out.update(nocc=space.nocc, nvir=space.nvir, retained=space.size,
                       strong=int(ref.strong.sum()), full=space.sector_size,
                       reference=round(ref.e_reference, 11), auxiliary=int(ref.cc.with_df.get_naoaux()))
            if n == 1:
                external = le.Problem(ref, sector)
                x = np.random.default_rng(733).normal(size=(2, space.size))
                z = np.stack([external.action(space, x, left=side) for side in (False, True)])
                out['pyscf_error'] = _max(z-answer)
                if out['pyscf_error'] > 1e-10:
                    raise RuntimeError('independent canonical projection mismatch')
                del external
        else:
            error, diag_error = _max(y-answer), _max(p.diagonal(space)-diag)
            if max(error, diag_error, abs(out['reference']-ref.e_reference)) > 1e-10:
                raise RuntimeError('spin-panel action mismatch')
            m.update(action_error=error, diagonal_error=diag_error)
        if mode != 'direct':
            start = perf_counter()
            roots = _roots(p, space)
            m['solve_and_check_s'] = round(perf_counter()-start, 5)
            if mode == 'back_transform':
                target = roots
                out.update(energy=roots.energies.round(10).tolist(),
                           projected_residual=_max(roots.projected_residual),
                           full_residual=roots.full_residual.round(10).tolist())
            else:
                m.update(energy_error=_max(roots.energies-target.energies),
                         residual_error=_max(roots.full_residual-target.full_residual))
                if max(m['energy_error'], m['residual_error']) > 1e-8:
                    raise RuntimeError('spin-panel spectrum mismatch')
        print(n, sector, spin, mode, m, flush=True)
        out[mode] = m
        del ref, space, p, y
    return out


def chains(sizes):
    rows = []
    for n in sizes:
        print('Running NH2 with', n-1, 'waters', flush=True)
        solver = _solver(_mf(n), ensure_minimum=True, T_CUT_PAIRS=.001, T_CUT_PNO=1e-4)
        boys, _ = boys_curvature(solver.mol, solver.orb.C_lmo[:, :-1])
        if boys['scaled_curvature'] < -1e-8 or boys['stationary_residual'] > 1e-9:
            raise RuntimeError('unverified localized DOMOs')
        # Load the orbital-fitting and PySCF integral routines before tracing.
        pair.from_dlpno(solver, missing='zero')
        for sector in SECTORS:
            for spin in SPINS:
                rows.append(dict(case(n, solver, sector, spin), boys=boys))
    return rows


def controls():
    """Direct Davidson roots vs the archived spin-sector controls."""
    ip = json.loads(DATA.with_name('local_ueom_orca7.json').read_text())
    ea = json.loads(DATA.with_name('local_uea_orca7.json').read_text())
    if ip['atom'] != ATOM or ea['meta']['atom'] != ATOM:
        raise ValueError('unexpected external control')
    mf = _mf(1)
    out = {}
    for label, options in [('ip', dict(T_CUT_PNO=1e-7)),
                           ('ea', dict(UNCUT, T_CUT_PNO=1e-4)), ('limit', UNCUT)]:
        # Match the original stationary-orbital controls. The chain timings
        # above use a checked minimum and can have different reduced sizes.
        ref = pair.from_dlpno(_solver(mf, tight=True, ensure_minimum=False, **options))
        for sector in SECTORS if label == 'limit' else [label.upper()]:
            p = pair.Problem(ref, sector)
            for spin in SPINS:
                space = ref.local_space(spin, sector=sector)
                roots = _roots(p, space)
                key = f'{label}_{sector}_{spin}'
                row = dict(reference=round(ref.e_reference, 11), retained=space.size,
                           full=space.sector_size, energy=roots.energies.round(10).tolist(),
                           residual=roots.full_residual.round(10).tolist(),
                           projected=_max(roots.projected_residual))
                if sector == 'IP':
                    branch = ip['limit' if label == 'limit' else 'pno']
                    target = branch['electrolites'][spin]
                    x = branch['orca'][spin]['energy'][:2]
                    row['orca_direct_delta'] = (roots.energies-x).round(10).tolist()
                elif label == 'limit':
                    target = ea['host']['0_'+spin]['bt']
                    for tag in ('RIunfiltered', 'BTzero'):
                        x = ea['external'][tag+spin.title()]['energy'][:2]
                        row['orca_'+tag+'_delta'] = (roots.energies-x).round(10).tolist()
                else:
                    target = ea['host']['0.0001_'+spin]['local']
                row.update(energy_error=_max(roots.energies-target['energy'][:2]),
                           residual_error=_max(roots.full_residual-target['residual'][:2]))
                if (target['dim'] != space.size or
                        max(row['energy_error'], row['residual_error']) > 1e-7):
                    raise RuntimeError(f'control mismatch in {key}: {row}')
                print(key, row, flush=True)
                out[key] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--controls', action='store_true')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 3])
    args = parser.parse_args()
    rows = controls() if args.controls else chains(args.sizes)
    data = dict(basis=BASIS, auxiliary=AUX, pyscf=pyscf.__version__,
                numpy=np.__version__, threads=lib.num_threads(), rows=rows)
    if args.out:
        args.out.write_text(json.dumps(data, indent=2)+'\n')
    elif not args.controls:
        archive = json.loads(DATA.read_text())
        for row in rows:
            key = ('waters', 'sector', 'spin')
            target = next(x for x in archive['rows'] if all(row[k] == x[k] for k in key))
            for field in ('retained', 'reference', 'strong', 'energy', 'full_residual'):
                np.testing.assert_allclose(row[field], target[field], atol=2e-7, rtol=0.)


if __name__ == '__main__':
    main()
