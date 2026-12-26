"""Local RI IP/EA scaling and validation on neutral water chains.

Run with two CPU threads. Use --out to record a new archive. By default
the numerical records are checked and the timings are printed only.
See docs/M3_LOCAL_EOM_RI.md for measurement scope.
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
from pyscf.cc.dfccsd import DFCCSD

from electrolites import local_eom as le, local_eom_ri as ri


DATA = Path(__file__).parent / 'data' / 'local_eom_ri.json'
BASIS = 'def2-svp'
AUX = 'def2-svp-ri'
CUTOFFS = (1e-4, 1e-6)
N = (1, 2, 3, 4)


def geometry(n):
    atoms = []
    for i in range(n):
        origin = np.array([2.93*i, .13*i*i, .06*i])
        atoms.append(('O', origin))
        theta = .34+.27*i
        a, b = np.cos(theta), np.sin(theta)
        rot = np.array([[a, -b, 0.], [b, a, 0.], [0., 0., 1.]])
        for h in ((.015, -.757, .587), (0., .757, .587)):
            atoms.append(('H', origin+rot@h))
    return atoms


def _ground(n):
    return _cc(geometry(n), n)


def _cc(atom, n, tight=False):
    mol = gto.M(atom=atom, basis=BASIS, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    c = DFCCSD(mf, frozen=n)
    c.with_df.auxbasis = AUX
    c.run(conv_tol=1e-12 if tight else 1e-10, conv_tol_normt=1e-10 if tight else 1e-8)
    if not c.converged:
        raise RuntimeError('unconverged DF-CCSD')
    return c


def _measure(c, space, x, local, control=None):
    gc.collect()
    # Python/NumPy allocations. Excludes reference, space and external
    # library workspaces. Time applications separately with tracing off.
    trace = control is None
    if trace:
        tracemalloc.start()
    try:
        before = perf_counter()
        if local:
            p = ri.Problem(c, space.sector).prepare(space)
            p.release_intermediates()
        elif control is None:
            p = le.Problem(c, space.sector)
        else:
            p = control
        setup = perf_counter()-before
        y = [p.action(space, x, left=left) for left in (False, True)]
        if trace:
            retained, peak = tracemalloc.get_traced_memory()
    finally:
        if trace:
            tracemalloc.stop()
    elapsed = []
    for _ in range(5):
        before = perf_counter()
        p.action(space, x)
        p.action(space, x, left=True)
        elapsed.append((perf_counter()-before)*.5)
    measurement = dict(median_ms=round(float(np.median(elapsed))*1000, 6))
    if trace:
        measurement.update(setup_s=round(setup, 6), peak=peak, retained=retained)
    return p, np.stack(y), measurement


def case(c, sector, cutoff, control=None):
    s = le.pno_space(c, sector, cutoff=cutoff, pair_cutoff=cutoff*.01 if sector == 'IP' else 0.)
    x = np.random.default_rng(1158).normal(size=s.size)
    p, y, local = _measure(c, s, x, True)
    size = p.action_bytes
    t0 = perf_counter()
    roots = p.solve_local(s, 2, method='davidson')
    local['solve_s'] = round(perf_counter()-t0, 6)
    local['payload'] = size
    del p
    control, z, canonical = _measure(c, s, x, False, control)
    error = abs(y-z).max(axis=1)
    if max(error) > 2e-10:
        raise RuntimeError('projected action failed the explicit coordinate check')
    # Use the independent full-space action to check actual solved vectors
    # on both sides. Differences outside the projection measure truncation.
    full, residual = [], []
    for left, rows in ((False, roots.right), (True, roots.left)):
        vec = s.expand(rows)
        d = control._image(s, vec, left) - roots.energies[:, None]*vec
        full.append(np.linalg.norm(d, axis=1)/np.linalg.norm(rows, axis=1))
        residual.append(np.linalg.norm(s.compress(d), axis=1)/np.linalg.norm(rows, axis=1))
    if np.max(residual) > 1e-8:
        raise RuntimeError('canonical projection rejected a local root')
    out = dict(nocc=s.nocc, nvir=s.nvir, aux=int(c.with_df.get_naoaux()),
               reference=round(c.e_tot, 11), retained=s.size, full=s.full_size,
               blocks=int(np.count_nonzero(s.ranks)), rank=int(s.ranks.max()),
               energy=roots.energies.round(10).tolist(), action_error=error.tolist(),
               projected=np.max(residual, axis=0).tolist(),
               residual=np.max(full, axis=0).tolist())
    return out, dict(local=local, canonical=canonical), control


def _check(row, target):
    for k in row:
        np.testing.assert_allclose(row[k], target[k], rtol=0, atol=2e-7, err_msg=k)


def adaptive(c, sector, control):
    s = le.pno_space(c, sector, cutoff=1e-4, pair_cutoff=1e-6 if sector == 'IP' else 0.)
    before = perf_counter()
    path = ri.Problem(c, sector).refine_local(s, 2, method='davidson', target=.02,
                                            add=4, max_steps=8)
    elapsed = perf_counter()-before
    if not path.converged or not all(m.accepted.all() for m in path.matches):
        raise RuntimeError('adaptive roots did not converge or changed character')
    # Independent validation only. Expand the final vectors once and compare
    # to a separate solve with every MO excitation in the original equations.
    last = path.steps[-1]
    s = last.space
    r, left = s.expand(last.right), s.expand(last.left)
    dr = control._image(s, r, False) - last.energies[:, None]*r
    dl = control._image(s, left, True) - last.energies[:, None]*left
    check = le.Roots(s, last.energies, c.e_tot, r, left, dr, dl, control.active_mo, None)
    norm_error = np.max(abs(check.full_residual-last.full_residual))
    if norm_error > 2e-10 or check.projected_residual.max() > 1e-8:
        raise RuntimeError('streamed diagnostics failed validation')
    before = perf_counter()
    target = control.solve(le.full_space(c, sector), 2, method='davidson', max_space=48)
    reference_time = perf_counter()-before
    match = le.track(check, target)
    if not match.accepted.all():
        raise RuntimeError('ambiguous assignment to full spectrum')
    out = dict(dim=[r.space.size for r in path.steps],
               energy=np.array([r.energies for r in path.steps]).round(10).tolist(),
               residual=np.array([r.full_residual for r in path.steps]).round(10).tolist(),
               matches=np.array([m.scores for m in path.matches]).round(10).tolist(),
               canonical=target.energies[match.order].round(10).tolist(),
               order=match.order.tolist(), scores=match.scores.round(10).tolist(),
               norm_error=float(norm_error))
    return out, dict(refine_s=round(elapsed, 6), canonical_s=round(reference_time, 6))


def water():
    """Use the exact geometry and controls of the existing ORCA 7 archive."""
    source = json.loads(DATA.with_name('local_eom_orca7.json').read_text())
    c = _cc(source['atom'], 1, tight=True)
    out = {}
    for sector, idx in [('IP', [0, 1, 2]), ('EA', [0, 1, 5])]:
        p = ri.Problem(c, sector)
        q = le.pno_space(c, sector, cutoff=0.)
        r = p.solve_local(q, max(idx)+1, method='dense', check_full=True)
        baseline = source['electrolites'][sector]['energy'][:len(r.energies)]
        np.testing.assert_allclose(r.energies, baseline, atol=1e-8, rtol=0.)
        for name in ('RI_3_true', 'local_tight', 'bt_tight'):
            orca = source['orca'][sector][name]['energy']
            out[sector+'_'+name] = (r.energies[idx]-orca).round(10).tolist()
        out[sector+'_full'] = r.energies.round(10).tolist()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--nwater', nargs='+', type=int, choices=N, default=N)
    args = parser.parse_args()
    records, times = {}, {}
    reference = json.loads(DATA.read_text())['records'] if args.out is None else None
    records['water'] = water()
    if reference is not None:
        _check(records['water'], reference['water'])
    print('archived ORCA comparisons', records['water'], flush=True)
    for n in args.nwater:
        c = _ground(n)
        for sector in ('IP', 'EA'):
            control = None
            for cutoff in CUTOFFS:
                key = f'{n}_{sector}_{cutoff:g}'
                record, measurements, control = case(c, sector, cutoff, control)
                print(key, record, measurements, flush=True)
                if reference is not None:
                    _check(record, reference[key])
                records[key] = record
                times[key] = measurements
            key = f'{n}_{sector}_adaptive'
            records[key], times[key] = adaptive(c, sector, control)
            print(key, records[key], times[key], flush=True)
            if reference is not None:
                _check(records[key], reference[key])
            del control
        del c
    if args.out:
        meta = dict(pyscf=pyscf.__version__, numpy=np.__version__, threads=lib.num_threads(),
                    basis=BASIS, aux=AUX, cutoffs=CUTOFFS, pair_fraction=.01)

        def block(rows):
            return ',\n'.join(f'    "{k}": '+json.dumps(v, allow_nan=False)
                              for k, v in rows.items())
        args.out.write_text('{\n  "meta": '+json.dumps(meta)+',\n  "records": {\n'+block(records)+
                            '\n  },\n  "timing": {\n'+block(times)+'\n  }\n}\n')


if __name__ == '__main__':
    main()
