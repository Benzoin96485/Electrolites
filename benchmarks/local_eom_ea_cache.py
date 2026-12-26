"""Fixed-state comparison of projected EA cache layouts on CPU or GPU.

Prepare the pair reference and solve control states once on CPU. Measure
new action objects on the same spaces, then repeat the eigensolve with
each policy. GPU timing includes transfers of the two input and output
rows. No timings or allocator sizes enter the numerical replay gate.
"""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import pyscf
from pyscf import gto, lib, scf

from electrolites import local_eom_pair as pair, local_ueom_pair as upair
from electrolites._local_eom_ri_action import _memory
from .local_eom import ATOM as WATER
from .local_eom_external import DATA as EXTERNAL, SOLVE
from .local_eom_pair import DATA as PAIR, _ground, _max
from .local_eom_ri import BASIS, geometry
from .local_ueom import ATOM, AUX
from .local_ueom_pair import DATA as UPAIR, _solver, boys_curvature
from .local_ueom_pair_scan import SCAN, PROTOCOLS
from .local_ueom_ri import _mf


DATA = EXTERNAL.with_name('local_eom_ea_cache.json')
CASES = ('water', 'nh2_svp', 'water2')
CHAINS = ('water4', 'nh2_2w')
POLICIES = ('local', 'auto', 'compact')
REPEATS = 7
BUILDS = 3


def _compare(roots, data):
    if roots.space.size != data['size'] or ('action' in data and roots.action_bytes != data['action']):
        raise RuntimeError('control space or legacy storage changed')
    np.testing.assert_allclose(roots.energies, data['energy'], rtol=0., atol=1e-7)


def _chains(name):
    if name == 'water4':
        ref = pair.from_dlpno(_ground(geometry(4), 4), missing='zero')
        archive = json.loads(PAIR.read_text())['chains']
        rows = [(pair, 'EA', ref.local_space('EA'), next(
            row for row in archive if row['waters'] == 4 and row['sector'] == 'EA'))]
    else:
        d = _solver(_mf(3), ensure_minimum=True, T_CUT_PAIRS=.001, T_CUT_PNO=1e-4)
        boys, _ = boys_curvature(d.mol, d.orb.C_lmo[:, :-1])
        if boys['scaled_curvature'] < -1e-8 or boys['stationary_residual'] > 1e-9:
            raise RuntimeError('unverified NH2 chain localized orbitals')
        ref = upair.from_dlpno(d, missing='zero')
        archive = json.loads(UPAIR.read_text())['rows']
        rows = [(upair, 'EA_'+r['spin'], ref.local_space(r['spin'], sector='EA'), r)
                for r in archive if r['waters'] == 2 and r['sector'] == 'EA']
    for cls, key, sp, old in rows:
        op = cls.Problem(ref, 'EA', mode='projected', ea_cache='local')
        x = op.solve_local(sp, 2, check_full=True, **SOLVE)
        size = sp.full_size if cls is pair else sp.sector_size
        if size != old['full'] or ref.strong.sum() != old['strong']:
            raise RuntimeError('chain dimensions or strong pairs changed')
        np.testing.assert_allclose(ref.e_reference, old['reference'], atol=1e-8, rtol=0.)
        np.testing.assert_allclose(x.full_residual, old['full_residual'], atol=1e-7, rtol=0.)
        _compare(x, dict(size=old['retained'], energy=old['energy'],
                         action=old['projected']['action']))
        yield key, ref, x, size


def _controls(name):
    if name in CHAINS:
        yield from _chains(name)
        return
    if name == 'water':
        ref = pair.from_dlpno(_ground(WATER, 1, limit=1e-5))
        op = pair.Problem(ref, 'EA', mode='projected', ea_cache='local')
        x = op.solve_local(ref.local_space('EA'), 2, **SOLVE)
        old = json.loads(PAIR.read_text())['water']['1e-05']['EA_local']
        _compare(x, dict(size=old['retained'], energy=old['energy']))
        yield 'local', ref, x, ref.full_space('EA').size
        return
    old = json.loads(EXTERNAL.read_text())[name]
    if name == 'water2':
        ref = pair.from_dlpno(_ground(geometry(2), 2), missing='zero')
        channels = [(pair, 'EA', ref.local_space('EA'), ref.full_space('EA'))]
    else:
        record = json.loads(SCAN.read_text())['records'][BASIS]
        mf = scf.UHF(gto.M(atom=ATOM, basis=BASIS, spin=1, verbose=0)).run(conv_tol=1e-13)
        if not mf.converged:
            raise RuntimeError('unconverged UHF')
        d = _solver(mf, tight=True, ensure_minimum=False,
                    c_lmo=np.array(record['frames']['stationary']), **PROTOCOLS['coarse'])
        ref = upair.from_dlpno(d, missing='mp2')
        channels = [(upair, 'EA_'+spin, ref.local_space(spin, sector='EA'),
                     ref.full_space(spin, sector='EA')) for spin in ('alpha', 'beta')]
    np.testing.assert_allclose(ref.e_reference, old['reference'], atol=1e-8, rtol=0.)
    for cls, key, seed, full in channels:
        op = cls.Problem(ref, 'EA', mode='projected', ea_cache='local')
        path = op.refine_local(seed, 2, target=.005, add=3, max_steps=12, estimate=True,
                               coverage=.9, weight='amplitude', **SOLVE)
        if not path.converged:
            raise RuntimeError('selection control did not converge')
        for x, data in zip(path.steps, old[key]['selected']['steps'], strict=True):
            _compare(x, data)
        yield key+'_seed', ref, path.steps[0], full.size
        yield key+'_selected', ref, path.steps[-1], full.size
        if name == 'water2':
            x = op.solve_local(full, 2, **SOLVE)
            _compare(x, dict(size=full.size, energy=old[key]['exact'][:2],
                             action=old[key]['full_action']))
            yield 'EA_identity', ref, x, full.size


def _sync(cp):
    if cp is not None:
        cp.cuda.get_current_stream().synchronize()


def _sample(make, cp, x, test, expected):
    sp = x.space
    pool = cp.get_default_memory_pool() if cp else None
    build = []
    for i in range(BUILDS):
        gc.collect()
        if cp:
            _sync(cp)
            pool.free_all_blocks()
            before = pool.used_bytes()
        start = perf_counter()
        p = make().prepare(sp)
        _sync(cp)
        build.append(perf_counter()-start)
        p.release_intermediates()
        if i+1 < BUILDS:
            del p
    diag = p.diagonal(sp)
    payload = _memory(p._op.data)
    assert payload+diag.nbytes == p.action_bytes
    info = asdict(p.ea_cache_info)
    info.update(action=p.action_bytes, build_s=round(float(np.median(build)), 7))
    if cp:
        gc.collect()
        _sync(cp)
        info.update(device=payload, pool=pool.used_bytes()-before)
        assert info['pool'] >= info['device']

    def cycle():
        return np.stack([p.action(sp, test, left=side) for side in (False, True)])

    elapsed = []
    for _ in range(1+REPEATS):
        start = perf_counter()
        result = cycle()
        _sync(cp)
        elapsed.append(perf_counter()-start)
    info.update(first_s=round(elapsed[0], 7), repeat_s=round(float(np.median(elapsed[1:])), 7))
    if cp:
        gc.collect()
        info['pool_after'] = pool.used_bytes()-before
    delta = _max(result-expected[0])
    diag_delta = _max(diag-expected[1])
    np.testing.assert_allclose(result, expected[0], atol=2e-11, rtol=0.)
    np.testing.assert_allclose(diag, expected[1], atol=2e-11, rtol=0.)
    y = p.solve_local(sp, 2, **SOLVE)
    np.testing.assert_allclose(y.energies, x.energies, rtol=0., atol=1e-8)
    residual = []
    for left, rows in [(False, x.right), (True, x.left)]:
        r = p.action(sp, rows, left=left)-x.energies[:, None]*rows
        residual.append(_max(np.linalg.norm(r, axis=1)/np.linalg.norm(rows, axis=1)))
    assert max(residual) <= 1.01e-8 and p._h is p._fit is None
    info.update(action_error=delta, diagonal_error=diag_delta, root_error=_max(y.energies-x.energies),
                residual=residual)
    del p
    if not cp:
        gc.collect()
        tracemalloc.start()
        p = make().prepare(sp)
        p.release_intermediates()
        gc.collect()
        info['traced_retained'], info['traced_peak'] = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return info


def _run(ref, x, full, cp):
    sp = x.space
    cls = upair if hasattr(sp, 'spin') else pair
    base = cls.Problem(ref, 'EA', mode='projected', ea_cache='local')
    test = np.random.default_rng(258).normal(size=(2, sp.size))
    expected = np.stack([base.action(sp, test, left=left)
                         for left in (False, True)]), base.diagonal(sp)
    del base
    data = dict(size=sp.size, full=full, energy=x.energies.round(11).tolist())
    for mode in POLICIES:
        def make():
            return cls.Problem(ref, 'EA', mode='projected', ea_cache=mode,
                               backend='gpu' if cp else 'cpu')

        row = data[mode] = _sample(make, cp, x, test, expected)
        print(sp.size, mode, row, flush=True)
    assert data['local']['action'] == x.action_bytes
    assert data['local']['action'] >= data['auto']['action'] >= data['compact']['action']
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES+CHAINS, nargs='+', default=CASES)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--out', type=Path)
    opts = parser.parse_args()
    cp = None
    data = dict(pyscf=pyscf.__version__, threads=lib.num_threads(), basis=BASIS, aux=AUX,
                builds=BUILDS, repeats=REPEATS)
    if opts.gpu:
        import cupy as cp
        data.update(cupy=cp.__version__, gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
        (cp.eye(8) @ cp.eye(8)).get()
    for name in opts.case:
        data[name] = {}
        for key, ref, roots, full in _controls(name):
            print(name, key, flush=True)
            data[name][key] = _run(ref, roots, full, cp)
    if opts.out:
        opts.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    else:
        old = json.loads(DATA.read_text())['gpu' if cp else 'cpu']
        for name in opts.case:
            for key, case in data[name].items():
                saved = old[name][key]
                np.testing.assert_allclose(case['energy'], saved['energy'], atol=1e-7, rtol=0.)
                for mode in POLICIES:
                    for field in ('action', 'factor_bytes', 'rotation_bytes', 'correlation_bytes',
                                  'legs', 'shared', 'links', 'link_batches'):
                        assert case[mode][field] == saved[mode][field]


if __name__ == '__main__':
    main()
