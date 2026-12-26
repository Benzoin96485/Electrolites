"""RHF STEOM from retained pair amplitudes and compressed charged roots.

Compare fixed-T local/complete IP and EA spectra with local_steom_orca7.json.
The cluster comparison measures host allocations through a complete singlet
solve in each implementation. Run with three BLAS threads.
"""
import argparse
import gc
import json
from pathlib import Path
import re
from time import perf_counter
import tracemalloc

import numpy as np
import pyscf
from pyscf import gto, lib, scf

from electrolites import local_eom as le, local_eom_pair as pair
from electrolites import local_steom as local, local_steom_pair as neutral
from electrolites.dlpno.reference_cpu import CPUDLPNO
from .local_steom import ATOM, AUX, DATA as ORCA, values
from .local_eom_pair import _ground, _max
from .local_eom_ri import BASIS, geometry

DATA = Path(__file__).parent / 'data' / 'local_steom_pair.json'


def _reference(mf, cut, core=True):
    x = mf.mo_coeff[:, int(core):5]
    solver = CPUDLPNO(mf, c_lmo=x @ le.boys(mf.mol, x), frozen_core=core,
                      triples=None, auxbasis=AUX, ORCA_COMPAT=True, T_CUT_PNO=cut,
                      T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_UV=0.,
                      T_CUT_DO_PRE=0., T_CUT_PAIRS=0., F_CUT=0., T_CUT_CLMO=0.,
                      T_CUT_CPAO=0., R_CONVERGENCE=1e-10, E_CONVERGENCE=1e-11)
    solver.kernel()
    return pair.from_dlpno(solver)


def _spectrum(model):
    s = model.solve(4, conv_tol=1e-9)
    t = model.solve(4, conv_tol=1e-9, triplet=True)
    ih = model.solve(4, conv_tol=1e-9, method='ih-fsmr')
    return dict(S=s.energies, T=t.energies, IH=ih.energies,
                active_S=s.active_character, f=model.simple_strengths(s),
                f_dressed=model.properties(s).oscillator,
                IP=model.ip.charged.energies, EA=model.ea.charged.energies,
                IP_weights=model.ip.charged.singles_weight,
                EA_weights=model.ea.charged.singles_weight)


def water():
    original = json.loads(ORCA.read_text())
    meta = original['meta']
    if (meta['atom'], meta['basis'], meta['aux'], meta['orca']) != (ATOM, BASIS, AUX, '7.0.0'):
        raise ValueError('different water controls')
    mf = scf.RHF(gto.M(atom=ATOM, basis=BASIS, verbose=0)).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    out = {}
    for cut in (1e-5, 1e-6, 1e-7, 0.):
        ref = _reference(mf, cut)
        for mode in ('DL', 'BT'):
            key = mode+f'{cut:g}'
            model = neutral.prepare(ref, 4, average='both', othresh=.005, vthresh=.005,
                                    full=mode == 'BT', conv_tol=1e-9, cache=True, mode='direct')
            x = _spectrum(model)
            old = original['host'][key]
            for name in ('IP', 'EA'):
                if (getattr(model, name.lower()).space.size != old[name+'_sizes'][-1]
                        or getattr(model, name.lower()).charged.used.tolist() != old[name+'_used']):
                    raise RuntimeError(f'{key} changed {name} spaces or selection')
            error = max(_max(a-old[k]) for k, a in x.items())
            if error > 1e-7:
                raise RuntimeError(f'{key} fixed-T archive discrepancy {error}')
            row = dict(spectrum={k: values(a) for k, a in x.items()}, error=error,
                       max_residual=[_max(h.steps[-1].full_residual) for h in (model.ip, model.ea)],
                       sizes=[h.space.size for h in (model.ip, model.ea)])
            for control, label in [(original['host']['C4'], 'canonical'),
                                   (original['external'][mode+'4'], 'orca_tight')]:
                row[label] = {k: _max(x[k]-control[k]) for k in ('S', 'T', 'f')}
            print(key, row, flush=True)
            out[key] = row
    return out


def _measure(solver, mode):
    opts = dict(active=(2, 2), min_singles=0., conv_tol=1e-9, max_cycle=200)
    gc.collect()
    tracemalloc.start()
    start = perf_counter()
    try:
        if mode == 'expanded':
            ref = le.back_transform(solver, missing='zero')
            t = ref.cc.t1.nbytes+ref.cc.t2.nbytes
            model = local.prepare(ref, **opts)
        else:
            ref = pair.from_dlpno(solver, missing='zero')
            t = ref.amplitude_bytes
            model = neutral.prepare(ref, mode=mode, cache=mode != 'direct', **opts)
        prep = perf_counter()-start
        retained, peak = tracemalloc.get_traced_memory()
        x = model.solve(3, conv_tol=1e-9)
        end = perf_counter()
        total = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    metrics = dict(prep_s=round(prep, 4), solve_s=round(end-start-prep, 4),
                   prep_retained=retained, prep_peak=peak, peak=total, amplitude_bytes=t,
                   links=getattr(model, 'cache_bytes', 0), residual=_max(x.residuals))
    if mode != 'expanded':
        metrics['frames'] = ref.frame_bytes
    return model, x, metrics


def cluster(n):
    solver = _ground(geometry(n), n)
    out = {}
    for mode in (('expanded', 'projected', 'direct') if n <= 2 else ('expanded', 'projected')):
        model, x, metrics = _measure(solver, mode)
        space, ea = model.ip.space, model.ea.space
        o, v = space.nocc, space.nvir
        if mode == 'expanded':
            out.update(occupied=o, virtual=v, singles=o*v, ip=space.size, ea=ea.size,
                       full_ip=space.full_size, full_ea=ea.full_size)
            z = np.random.default_rng(719).normal(size=(2, o, v))
            a = model.singles.singles_hamiltonian()
            actions = [z.reshape(len(z), -1) @ b for b in (a.T, a)]
            del a
        else:
            metrics['action_error'] = max(
                _max(model.matvec(z, left=left).reshape(len(z), -1)-b)
                for left, b in zip((False, True), actions))
        result = dict(S=x.energies, T=model.solve(3, triplet=True, conv_tol=1e-9).energies,
                      f=model.properties(x).oscillator, active=x.active_character)
        if mode == 'expanded':
            out['spectrum'] = {k: values(a) for k, a in result.items()}
            target = result
        else:
            error = metrics['error'] = max(_max(a-target[k]) for k, a in result.items())
            if error > 1e-7 or metrics['action_error'] > 1e-7:
                raise RuntimeError(f'{n} waters {mode} disagrees with expanded STEOM')
        out[mode] = metrics
        print(n, mode, metrics, flush=True)
        del model, x
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--section', choices=['water', 'clusters'])
    args = parser.parse_args()
    actual = dict(pyscf=pyscf.__version__, threads=lib.num_threads(), basis=BASIS, aux=AUX)
    if args.section != 'clusters':
        actual['water'] = water()
    if args.section != 'water':
        actual['clusters'] = {str(n): cluster(n) for n in range(1, 5)}
    if args.out:
        raw = json.dumps(actual, indent=2, allow_nan=False)
        compact = re.sub(r'\[[^\[\]]*\]', lambda m: json.dumps(json.loads(m[0])), raw)
        args.out.write_text(compact+'\n')
    else:
        recorded = json.loads(DATA.read_text())
        for group in ('water', 'clusters'):
            for key, row in actual.get(group, {}).items():
                previous = recorded[group][key]
                for name, values_ in row['spectrum'].items():
                    np.testing.assert_allclose(values_, previous['spectrum'][name],
                                               atol=1e-7, rtol=0., err_msg=group+'/'+key)
                for name in ('sizes', 'ip', 'ea', 'singles'):
                    if row.get(name) != previous.get(name):
                        raise RuntimeError(f'changed {group}/{key} {name}')


if __name__ == '__main__':
    main()
