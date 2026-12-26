"""Ground-pair-only RHF IP/EA projection and strip-memory checks.

Run from the checkout with three CPU threads. The separate water limit
reads the original ORCA 7 numerical archive. It never launches ORCA.
"""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import pyscf
from pyscf import gto, lib, scf

from electrolites import local_eom as le, local_eom_pair as pair, local_eom_ri as ri
from electrolites.dlpno.reference_cpu import CPUDLPNO
from .local_eom import ATOM
from .local_eom_ri import AUX, BASIS, geometry


DATA = Path(__file__).parent / 'data' / 'local_eom_pair.json'
ORCA = DATA.with_name('local_eom_orca7.json')
MODES = ('back_transform', 'projected', 'direct')


def _ground(atom, n, *, limit=None):
    mf = scf.RHF(gto.M(atom=atom, basis=BASIS, verbose=0)).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError('unconverged RHF')
    x = mf.mo_coeff[:, n:5*n]
    if limit is None:
        opts = dict(T_CUT_PAIRS=.001, T_CUT_PNO=1e-5, E_CONVERGENCE=1e-10,
                    R_CONVERGENCE=1e-9)
    else:
        opts = dict(T_CUT_PNO=limit, R_CONVERGENCE=1e-10, E_CONVERGENCE=1e-11)
        if not limit:
            opts.update(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_UV=0.,
                        T_CUT_DO_PRE=0., T_CUT_PAIRS=0., F_CUT=0., T_CUT_CLMO=0.,
                        T_CUT_CPAO=0.)
    solver = CPUDLPNO(mf, c_lmo=x @ le.boys(mf.mol, x), triples=None,
                      auxbasis=AUX, ORCA_COMPAT=True, **opts)
    solver.kernel()
    return solver


def _max(x):
    return float(f'{np.max(abs(x)):.6g}')


def _roots(p, space):
    return p.solve_local(space, 2, method='davidson', check_full=True, max_space=48)


def water():
    """Direct solves against independent DF-CCSD and archived ORCA controls."""
    original = json.loads(ORCA.read_text())
    if original['atom'] != ATOM or original['basis'].lower() != BASIS or original['aux'] != AUX:
        raise ValueError('different water control')
    host = original['electrolites']
    out = {}
    for cut in (1e-5, 0.):
        ref = pair.from_dlpno(_ground(ATOM, 1, limit=cut))
        control = host['dlpno'][str(cut)]
        if abs(control['reference']-ref.e_reference) > 1e-8:
            raise RuntimeError('water reference check failed')
        row = dict(reference=round(ref.e_reference, 11))
        for sector in ('IP', 'EA'):
            p = pair.Problem(ref, sector)
            for key, space in (('local', ref.local_space(sector)), ('bt', ref.full_space(sector))):
                roots = _roots(p, space)
                name = key+'_'+(str(cut) if cut else 'tight')
                orca = original['orca'][sector][name]
                if orca['version'] != '7.0.0':
                    raise ValueError('unexpected ORCA version')
                error = _max(roots.energies-control[sector][key]['energy'])
                if error > 1e-8:
                    raise RuntimeError(f'water pair projection failed at {cut} {sector} {key}')
                row[sector+'_'+key] = dict(
                    retained=space.size, energy=roots.energies.round(10).tolist(),
                    projected=_max(roots.projected_residual), full=_max(roots.full_residual),
                    canonical_error=_max(roots.energies-host[sector]['energy'][:2]),
                    fixed_t_error=error, orca_key=name,
                    orca_delta=(roots.energies-orca['energy'][:2]).round(10).tolist())
                print(cut, sector, key, row[sector+'_'+key], flush=True)
        out[str(cut)] = row
    return out


def _measure(solver, sector, missing, mode):
    """Trace from reference construction through a left and right action."""
    gc.collect()
    tracemalloc.start()
    try:
        start = perf_counter()
        if mode == 'back_transform':
            ref = le.back_transform(solver, missing=missing)
            t_bytes = ref.cc.t1.nbytes+ref.cc.t2.nbytes
            p = ri.Problem(ref, sector)
        else:
            ref = pair.from_dlpno(solver, missing=missing)
            t_bytes = ref.amplitude_bytes
            p = pair.Problem(ref, sector, mode=mode)
        space = ref.local_space(sector)
        p.prepare(space)
        setup = perf_counter()-start
        keep, peak = tracemalloc.get_traced_memory()
        x = np.random.default_rng(234).normal(size=(2, space.size))
        y = np.stack([p.action(space, x, left=left) for left in (False, True)])
        total = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    elapsed = []
    for _ in range(1 if mode == 'direct' else 5):
        start = perf_counter()
        for left in (False, True):
            p.action(space, x, left=left)
        elapsed.append(perf_counter()-start)
    m = dict(setup_s=round(setup, 5), setup_peak=peak, setup_retained=keep,
             peak_with_actions=total, left_right_s=round(float(np.median(elapsed)), 6),
             action=p.action_bytes, amplitudes=t_bytes)
    if mode != 'back_transform':
        m['frames'] = ref.frame_bytes
    return ref, space, p, y, m


def case(n, solver, sector, missing):
    """Compare both direct and cached projections to the original RI path."""
    out = dict(waters=n, sector=sector, missing=missing)
    for mode in MODES:
        ref, space, p, y, metrics = _measure(solver, sector, missing, mode)
        if mode == 'back_transform':
            target = y
            diagonal = p.diagonal(space)
            out.update(nocc=space.nocc, nvir=space.nvir, retained=space.size,
                       strong=int(ref.strong.sum()), full=space.full_size,
                       max_rank=int(space.ranks.max()), reference=round(ref.e_reference, 11),
                       auxiliary=int(ref.cc.with_df.get_naoaux()))
            if n <= 2:
                external = le.Problem(ref, sector)
                x = np.random.default_rng(234).normal(size=(2, space.size))
                test = np.stack([external.action(space, x, left=s) for s in (False, True)])
                out['pyscf_error'] = _max(test-target)
                if out['pyscf_error'] > 1e-10:
                    raise RuntimeError('independent canonical action check failed')
        else:
            error = _max(y-target)
            diag = _max(p.diagonal(space)-diagonal)
            if max(error, diag, abs(out['reference']-ref.e_reference)) > 1e-10:
                raise RuntimeError('fixed-T panel identity failed')
            metrics.update(action_error=error, diagonal_error=diag)
        if mode != 'direct' or n == 1:
            start = perf_counter()
            roots = _roots(p, space)
            metrics['solve_and_check_s'] = round(perf_counter()-start, 5)
            if mode == 'back_transform':
                answer = roots
                out.update(energy=roots.energies.round(10).tolist(),
                           projected_residual=_max(roots.projected_residual),
                           full_residual=roots.full_residual.round(10).tolist())
                if n <= 2:
                    norms = []
                    for left, z in ((False, roots.right), (True, roots.left)):
                        w = space.expand(z)
                        d = external._image(space, w, left)-roots.energies[:, None]*w
                        norms.append(np.linalg.norm(d, axis=1)/np.linalg.norm(w, axis=1))
                    out['pyscf_residual_error'] = _max(np.maximum(*norms)-roots.full_residual)
                    if out['pyscf_residual_error'] > 1e-10:
                        raise RuntimeError('independent canonical residual check failed')
                    del external
            else:
                metrics.update(energy_error=_max(roots.energies-answer.energies),
                               residual_error=_max(roots.full_residual-answer.full_residual))
                if max(metrics['energy_error'], metrics['residual_error']) > 1e-8:
                    raise RuntimeError('panel eigensolution check failed')
        out[mode] = metrics
        print(n, sector, missing, mode, metrics, flush=True)
        del ref, p, space, y
    return out


def run(nwater):
    out = dict(basis=BASIS, auxiliary=AUX, pyscf=pyscf.__version__,
               numpy=np.__version__, threads=lib.num_threads(), chains=[])
    # Load the ground, fitting and eigensolver libraries before tracing.
    out['water'] = water()
    for n in nwater:
        solver = _ground(geometry(n), n)
        for missing in (('zero', 'mp2') if n <= 2 else ('zero',)):
            for sector in ('IP', 'EA'):
                out['chains'].append(case(n, solver, sector, missing))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--nwater', type=int, nargs='+', default=[1, 2, 3, 4])
    args = parser.parse_args()
    values = run(args.nwater)
    if args.out:
        args.out.write_text(json.dumps(values, indent=2)+'\n')
        return
    archive = json.loads(DATA.read_text())
    for row in values['chains']:
        key = ('waters', 'sector', 'missing')
        control = next(x for x in archive['chains'] if all(row[k] == x[k] for k in key))
        for field in ('retained', 'reference', 'strong', 'energy', 'full_residual'):
            np.testing.assert_allclose(row[field], control[field], atol=2e-7, rtol=0.)


if __name__ == '__main__':
    main()
