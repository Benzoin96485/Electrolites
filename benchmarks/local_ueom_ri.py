"""RI spin EOM projections on NH2 plus zero to two water molecules.

Run with two CPU threads. Timings exclude reference calculations and
PNO generation. See docs/M3_LOCAL_UEOM_RI.md for measurement scope.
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
from pyscf.cc.dfuccsd import DFUCCSD

from electrolites import local_ueom as le, local_ueom_ri as ri
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from .local_eom_ri import geometry
from .local_ueom import ATOM, AUX, UNCUT


DATA = Path(__file__).parent / 'data' / 'local_ueom_ri.json'
BASIS = 'def2-svp'
N = (1, 2, 3)
CUTOFFS = (1e-4, 1e-6)
SPINS = ('alpha', 'beta')
SECTORS = ('IP', 'EA')


def _mf(n):
    chain = geometry(n)
    chain[:3] = [('N', (0., 0., 0.)), ('H', (.03, .8, .62)), ('H', (0., -.82, .59))]
    mol = gto.M(atom=chain, basis=BASIS, spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('unconverged UHF')
    return mf


def _ground(n):
    c = DFUCCSD(_mf(n), frozen=n)
    c.with_df.auxbasis = AUX
    c.run(conv_tol=1e-10, conv_tol_normt=1e-8, max_cycle=100)
    if not c.converged:
        raise RuntimeError('unconverged DF-UCCSD')
    return c


def _validate(root, reference):
    energy = np.max(abs(root.energies-reference['energy']))
    residue = np.max(abs(root.dyson.residue-reference['residue']))
    residual = np.max(abs(root.full_residual-reference['residual']))
    if max(energy, residue, residual) > 1e-7 or root.space.size != reference['dim']:
        raise RuntimeError('independent joint-spin archive mismatch')
    return dict(dim=root.space.size, energy=root.energies.round(10).tolist(),
                residue=root.dyson.residue.round(10).tolist(),
                replay_error=[float(energy), float(residue), float(residual)])


def qro():
    """Compare archived full-space projections and selected independent ORCA lines."""
    ip = json.loads(DATA.with_name('local_ueom_orca7.json').read_text())
    ea = json.loads(DATA.with_name('local_uea_orca7.json').read_text())
    if ip['atom'] != ATOM or ea['meta']['atom'] != ATOM:
        raise ValueError('unexpected geometry in the external controls')
    mf = _mf(1)
    out = {}
    for label, options in [('pno', dict(T_CUT_PNO=1e-7)),
                           ('ea', dict(UNCUT, T_CUT_PNO=1e-4)), ('limit', UNCUT)]:
        d = CPUUDLPNO(mf, reference='qro', triples=None, auxbasis=AUX,
                      E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, **options)
        d.kernel()
        ref = le.back_transform(d)
        for sector in SECTORS:
            if label == 'pno' and sector == 'EA' or label == 'ea' and sector == 'IP':
                continue
            problem = ri.Problem(ref, sector)
            for spin in SPINS:
                space = ref.local_space(spin, sector=sector)
                key = f'{"limit" if label == "limit" else "pno"}_{sector}_{spin}'
                print('QRO', key, space.size, flush=True)
                if sector == 'IP':
                    root = problem.solve(space, 6, method='dense', dyson='fixed_t')
                    target = ip[label]['electrolites'][spin]
                    row = _validate(root, target)
                    order = [0, 1, 2 if spin == 'alpha' else 3]
                    lines = root.energies[order]
                    direct = ip[label]['orca'][spin]['energy']
                    row['direct_delta'] = (lines-direct).round(10).tolist()
                    if label == 'limit':
                        for tag in ('ri', 'zero_pno'):
                            line = ip['controls'][spin][tag]['energy']
                            row[tag+'_delta'] = (lines-line).round(10).tolist()
                else:
                    count = 5 if label == 'limit' else 2
                    root = problem.solve(space, count, max_space=80, max_cycle=180,
                                         method='davidson', dyson='fixed_t')
                    if label == 'limit':
                        target = ea['host']['0_'+spin]['bt']
                    else:
                        target = ea['host']['0.0001_'+spin]['local']
                    row = _validate(root, target)
                    if label == 'limit':
                        ctrl = ea['external']['RIunfiltered'+spin.title()]['energy']
                        row['ri_delta'] = (root.energies[:3]-ctrl).round(10).tolist()
                        # The BT series selects different satellites. Compare
                        # the two unambiguous main lines only.
                        bt = ea['external']['BTzero'+spin.title()]['energy']
                        row['bt_delta'] = (root.energies[:2]-bt[:2]).round(10).tolist()
                    else:
                        path = problem.refine_local(space, 2, target=1e-3, add=4,
                                                    max_steps=8, method='davidson')
                        if not path.converged or not all(x.accepted.all() for x in path.matches):
                            raise RuntimeError('EA refinement lost roots')
                        row['sequence'] = [x.space.size for x in path.steps]
                        row['full_residual'] = [float(x.full_residual.max()) for x in path.steps]
                        old = ea['host']['0.0001_'+spin]['adaptive']
                        if old['dim'] != row['sequence']:
                            raise RuntimeError('streamed domain sizes disagree with full refinement')
                        err = abs(np.array([x.energies for x in path.steps])-old['energy']).max()
                        if err > 1e-7:
                            raise RuntimeError('streamed domains differ from full refinement')
                        row['refine_error'] = float(err)
                out[key] = row
    return out


def _measure(c, space, x, local, control=None):
    """One right and one left vector. Compare identical input coordinates."""
    gc.collect()
    trace = control is None
    if trace:
        tracemalloc.start()
    report = {}
    try:
        start = perf_counter()
        if local:
            p = ri.Problem(c, space.sector).prepare(space)
            p.release_intermediates()
            report['payload'] = int(p.action_bytes)
        else:
            p = le.Problem(c, space.sector) if control is None else control
        if trace:
            report['setup_s'] = round(perf_counter()-start, 6)
        z = np.stack([p.action(space, x, left=left) for left in (False, True)])
        if trace:
            report['retained'], report['peak'] = tracemalloc.get_traced_memory()
    finally:
        if trace:
            tracemalloc.stop()
    elapsed = []
    for _ in range(3):
        start = perf_counter()
        p.action(space, x)
        p.action(space, x, left=True)
        elapsed.append((perf_counter()-start)*.5)
    report['median_ms'] = round(float(np.median(elapsed))*1000, 6)
    return p, z, report


def case(c, sector, spin, cutoff, control=None):
    from electrolites._local_ueom_ri_residual import assess

    s = le.pno_space(c, spin, sector=sector, cutoff=cutoff,
                     pair_cutoff=cutoff*.01 if sector == 'IP' else 0.)
    x = np.random.default_rng(4901).normal(size=s.size)
    p, y, local = _measure(c, s, x, True)
    start = perf_counter()
    roots = p.solve_local(s, 2, method='davidson', max_space=55, max_cycle=180)
    local['solve_s'] = round(perf_counter()-start, 6)
    # Explicitly measure the extra peak of restoring RI factors and
    # streaming both residuals after the release above.
    gc.collect()
    tracemalloc.start()
    try:
        start = perf_counter()
        residual, _ = assess(p._dressed(s), p._op, roots)
        local['check_s'] = round(perf_counter()-start, 6)
        local['check_peak'] = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    del p
    control, z, baseline = _measure(c, s, x, False, control)
    error = abs(y-z).max(axis=1)
    if max(error) > 2e-10:
        raise RuntimeError('independent projected action mismatch')
    full, projected = [], []
    for left, rows in ((False, roots.right), (True, roots.left)):
        vec = s.expand(rows)
        diff = control._image(s, vec, left) - roots.energies[:, None]*vec
        norm = np.linalg.norm(rows, axis=1)
        full.append(np.linalg.norm(diff, axis=1)/norm)
        projected.append(np.linalg.norm(s.compress(diff), axis=1)/norm)
    check = np.max(abs(np.max(full, axis=0)-residual))
    if check > 2e-10 or np.max(projected) > 1e-8:
        raise RuntimeError('independent root or full residual mismatch')
    record = dict(reference=round(c.e_tot, 11), nocc=list(map(int, s.nocc)),
                  nvir=list(map(int, s.nvir)), aux=int(c.with_df.get_naoaux()),
                  retained=s.size, sector=s.sector_size, full=s.full_size,
                  blocks=int(np.count_nonzero(s.ranks)), rank=int(s.ranks.max()),
                  energy=roots.energies.round(10).tolist(), action_error=error.tolist(),
                  projected=np.max(projected, axis=0).tolist(), residual=residual.tolist(),
                  norm_error=float(check))
    return record, dict(local=local, joint=baseline), control


def adaptive(c, sector, spin, control):
    """Refine two roots and match them to a complete-sector solve."""
    from dataclasses import replace

    s = le.pno_space(c, spin, sector=sector, cutoff=1e-4,
                     pair_cutoff=1e-6 if sector == 'IP' else 0.)
    p = ri.Problem(c, sector)
    options = dict(method='davidson', max_space=55, max_cycle=180)
    start = perf_counter()
    path = p.refine_local(s, 2, target=.02, add=2 if sector == 'IP' else 4,
                          max_steps=12, **options)
    elapsed = perf_counter()-start
    last = path.steps[-1]
    full = replace(le.full_space(c, spin, sector=sector), occupied=s.occupied)
    start = perf_counter()
    target = p.solve_local(full, 3, **options)
    reference_s = perf_counter()-start
    match = le.track(last, target)
    if not path.converged or not match.accepted.all():
        raise RuntimeError('adaptive endpoint not resolved against full sector')
    # Use the separate joint-spin solver for both residual checks.
    errors = []
    for r in (last, target):
        checks = []
        for left, rows in ((False, r.right), (True, r.left)):
            vec = r.space.expand(rows)
            error = control._image(r.space, vec, left) - r.energies[:, None]*vec
            norm = np.linalg.norm(rows, axis=1)
            checks.append(np.linalg.norm(error, axis=1)/norm)
            projected = np.linalg.norm(r.space.compress(error), axis=1)/norm
            if projected.max() > 1e-8:
                raise RuntimeError('adaptive projection rejected by joint-spin equations')
        errors.append(float(np.max(abs(np.max(checks, axis=0)-r.full_residual)))
                      if r.full_residual is not None else float(np.max(checks)))
    data = dict(dim=[x.space.size for x in path.steps], sector=s.sector_size,
                energy=np.array([x.energies for x in path.steps]).round(10).tolist(),
                residual=np.array([x.full_residual for x in path.steps]).round(10).tolist(),
                matches=np.array([x.scores for x in path.matches]).round(10).tolist(),
                accepted=[bool(x.accepted.all()) for x in path.matches],
                order=match.order.tolist(), score=match.scores.round(10).tolist(),
                full=target.energies[match.order].round(10).tolist(), check=errors)
    return data, dict(refine_s=round(elapsed, 6), complete_s=round(reference_s, 6))


def _check(record, reference):
    if set(record) != set(reference):
        raise ValueError('missing archived comparison')
    for k in record:
        np.testing.assert_allclose(record[k], reference[k], rtol=0., atol=2e-7, err_msg=k)


def _write(path, records, times):
    meta = dict(pyscf=pyscf.__version__, numpy=np.__version__, threads=lib.num_threads(),
                basis=BASIS, aux=AUX, cutoffs=CUTOFFS, pair_fraction=.01)

    def block(rows):
        return ',\n'.join(f'    "{k}": '+json.dumps(v, allow_nan=False) for k, v in rows.items())
    path.write_text('{\n  "meta": '+json.dumps(meta)+',\n  "records": {\n'+block(records)+
                    '\n  },\n  "timing": {\n'+block(times)+'\n  }\n}\n')


def run(out=None, systems=N):
    records, times = qro(), {}
    reference = json.loads(DATA.read_text())['records'] if out is None else None
    if reference is not None:
        for k, row in records.items():
            _check(row, reference[k])
    for n in systems:
        c = _ground(n)
        for sector in SECTORS:
            control = None
            for spin in SPINS:
                for cut in CUTOFFS:
                    key = f'{n}_{sector}_{spin}_{cut:g}'
                    row, timing, control = case(c, sector, spin, cut, control)
                    print(key, row, timing, flush=True)
                    if reference is not None:
                        _check(row, reference[key])
                    records[key], times[key] = row, timing
                if n == 2:
                    key = f'{n}_{sector}_{spin}_adaptive'
                    row, timing = adaptive(c, sector, spin, control)
                    print(key, row, timing, flush=True)
                    if reference is not None:
                        _check(row, reference[key])
                    records[key], times[key] = row, timing
            del control
        del c
    if out is not None:
        _write(out, records, times)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--units', nargs='+', type=int, choices=N, default=N)
    args = parser.parse_args()
    run(args.out, args.units)
