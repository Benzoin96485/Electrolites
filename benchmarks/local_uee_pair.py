"""Spin-conserving pair EE, fixed-T bra and spin-resolved IP/EA amplitudes.

All quantities in hartree unless indicated. For the external comparison
read the existing ORCA 7 archives. Use two BLAS threads for resource runs.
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
from pyscf.cc import eom_uccsd
from pyscf.cc.dfuccsd import DFUCCSD

from electrolites import local_eom, local_uee_pair as ee
from electrolites import local_ueom as le, local_ueom_pair as pair, local_ueom_pair_dyson as dy
from .local_eom_pair import _max
from .local_ueom import ATOM, AUX, UNCUT
from .local_ueom_pair import _solver

DATA = Path(__file__).parent / 'data' / 'local_uee_pair.json'
CH2 = 'C 0 0 0; H .03 .89 .74; H 0 -.91 .69'
CASES = ('small', 'qro', 'rohf', 'triplet', 'limit')
CUTS = dict(T_CUT_PAIRS=.004, T_CUT_PNO=1e-4)


def _case(name):
    atom, spin = (CH2, 2) if name == 'triplet' else (ATOM, 1)
    basis = '6-31g' if name in ('small', 'triplet') else 'def2-svp'
    kind = 'rohf' if name == 'rohf' else 'qro'
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('UHF failed')
    limit = name == 'limit'
    opt = UNCUT if limit else CUTS
    solver = _solver(mf, kind, tight=True, ensure_minimum=True, **opt)
    ref = pair.from_dlpno(solver)
    if limit:
        cc = DFUCCSD(ref.cc._scf, frozen=1)
        cc.with_df.auxbasis = AUX
        cc.run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=150)
        if not cc.converged or abs(cc.e_tot-ref.e_reference) > 1e-8:
            raise RuntimeError('independent DF-UCCSD ground reference disagrees')
    else:
        bt = le.back_transform(solver)
        cc = bt.cc
    cc.conv_tol_normt = 1e-11
    local_eom._lambda(cc, False)
    info = dict(name=name, atom=atom, spin=spin, basis=basis, reference=kind,
                selection='uncut' if limit else CUTS, strong=int(ref.strong.sum()),
                energy=round(ref.e_reference, 11), control=round(float(cc.e_tot), 11),
                t_bytes=ref.amplitude_bytes, frame_bytes=ref.frame_bytes,
                expanded_t_bytes=sum(x.nbytes for x in (*cc.t1, *cc.t2)))
    return ref, cc if limit else bt, info


def _actions(ref, space, mode):
    """Measure construction and both applications. Use fresh operators."""
    gc.collect()
    tracemalloc.start()
    try:
        start = perf_counter()
        p = ee.Problem(ref, mode=mode)
        p.prepare(space)
        setup_s = perf_counter()-start
        keep, peak = tracemalloc.get_traced_memory()
        rows = np.random.default_rng(251).normal(size=(2, space.size))
        result = np.stack([p.action(space, rows, left=side) for side in (False, True)])
        total = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    times = []
    for _ in range(3):
        start = perf_counter()
        for left in (False, True):
            p.action(space, rows, left=left)
        times.append(perf_counter()-start)
    info = dict(setup_s=round(setup_s, 5), setup_peak=peak, setup_retained=keep,
                action_peak=total, cache=p.cache_bytes,
                two_sides_s=round(float(np.median(times)), 6))
    return info, result


def _neutral(ref, cc, explicit):
    p = ee.Problem(ref, mode='projected')
    local, full = p.local_space(), p.full_space()
    direct, a = _actions(ref, local, 'direct')
    projected, b = _actions(ref, local, 'projected')
    error = _max(a-b)
    if error > 1e-10:
        raise RuntimeError('projected and direct actions disagree')
    op = eom_uccsd.EOMEESpinKeep(cc)
    h = op.make_imds()
    def reference(rows):
        return np.stack([op.matvec(x, h) for x in rows])

    path = p.refine(local, 2, left=True, tol=1e-9, target=1e-8, max_cycle=160, add=4,
                    max_steps=14, coverage=.95, max_space=60)
    if not path.converged:
        raise RuntimeError('neutral refinement did not converge')
    out = dict(full=full.size, direct=direct, projected=projected, action_error=error,
               steps=[], warnings=list(path.warnings))
    for i, roots in enumerate(path.steps):
        x = roots.space.expand(roots.right)
        res = reference(x)-roots.energies[:, None]*x
        right_error = np.linalg.norm(res, axis=1)
        item = dict(dim=roots.space.size, energy=roots.energies.round(11).tolist(),
                    projected=_max(roots.projected_residual),
                    residual=roots.full_residual.round(11).tolist(),
                    right_control=right_error.round(11).tolist(),
                    singles=roots.singles_weight.round(9).tolist(), cache=roots.cache_bytes)
        if i:
            match = path.matches[i-1]
            item.update(order=match.order.tolist(), scores=match.scores.round(9).tolist(),
                        accepted=match.accepted.tolist())
        if np.any(right_error > roots.full_residual+1e-8):
            raise RuntimeError('independent EE right action disagrees')
        out['steps'].append(item)
    limit = p.solve(full, 2, left=True, check_full=True, tol=1e-9, max_cycle=160, max_space=60)
    out.update(limit=limit.energies.round(11).tolist(),
               limit_residual=_max(limit.full_residual))
    if _max(limit.energies-roots.energies) > 1e-8:
        raise RuntimeError('refinement changed root identity')
    if explicit:
        # Independent PySCF matvecs on every canonical determinant, including
        # sectors of the same M_s that need not be spin pure.
        mat = reference(np.eye(full.size)).T
        w = np.linalg.eigvals(mat)
        low = w[np.argsort(w.real)[:2]]
        out['explicit'] = low.real.round(11).tolist()
        out['explicit_error'] = _max(low-limit.energies)
        if out['explicit_error'] > 1e-8:
            raise RuntimeError('full diagonalization disagrees with Davidson')
        for step, item in zip(path.steps, out['steps']):
            r, dual = step.space.expand(step.right), step.space.expand(step.left)
            err = [np.linalg.norm(y @ m-step.energies[:, None]*y, axis=1)
                   /np.linalg.norm(y, axis=1) for y, m in ((r, mat.T), (dual, mat))]
            item['full_check'] = _max(np.maximum(*err)-step.full_residual)
            if item['full_check'] > 1e-9:
                raise RuntimeError('left or right full residual disagrees')
    return out


def _bra(ref, cc):
    exact = cc.amplitudes_to_vector(cc.l1, cc.l2)
    path = dy.refine_lambda(ref, mode='projected', target=1e-8, tol=1e-10, add=4,
                            coverage=.95, max_steps=18, warm_start=True)
    data = []
    for a in path.steps:
        diff = a.space.expand(a.lam)-exact
        data.append(dict(dim=a.space.size, cache=a.cache_bytes, matvecs=a.matvecs,
                         projected=_max(a.projected_residual), residual=_max(a.full_residual),
                         lambda_error=_max(diff)))
    if not path.converged or data[-1]['lambda_error'] > 1e-8:
        raise RuntimeError('Lambda did not recover the reference')
    return path, dict(reference_singles=_max(path.steps[0].singles_residual), steps=data)

def _charged(ref, control, path, limit):
    out = {}
    for sector in ('IP', 'EA'):
        p = pair.Problem(ref, sector, mode='projected')
        full = le.Problem(control, sector)
        for spin in ('alpha', 'beta'):
            space = ref.local_space(spin, sector=sector)
            roots = p.solve_local(space, 2, method='davidson', tol=1e-9,
                                  check_full=True, max_cycle=160, max_space=60)
            # Hold charged rows fixed across Lambda steps and the full-tensor control.
            exact = full._properties(roots.energies, space.expand(roots.right),
                                     space.expand(roots.left))
            row = dict(dim=space.size, energy=roots.energies.round(11).tolist(),
                       residual=roots.full_residual.round(11).tolist(),
                       exact_residue=exact.residue.round(11).tolist(), steps=[])
            for bra in path.steps:
                d = dy.orbitals(bra, roots)
                data = dict(residue=d.residue.round(11).tolist(),
                            residue_error=_max(d.residue-exact.residue),
                            pole_error=_max(d.pole_strength-exact.pole_strength),
                            charged_error=_max(np.subtract(d.charged_mo, exact.charged_mo)),
                            ground_error=_max(np.subtract(d.ground_mo, exact.ground_mo)))
                row['steps'].append(data)
            if (max(x['charged_error'] for x in row['steps']) > 1e-8
                    or max(data[k] for k in ('residue_error', 'pole_error', 'ground_error')) > 1e-8):
                raise RuntimeError('independent Dyson amplitudes disagree')
            if limit:
                _compare_archives(row, sector, spin, roots, d)
            out[sector+'_'+spin] = row
    return out


def _compare_archives(row, sector, spin, roots, d):
    if sector == 'IP':
        raw = json.loads(DATA.with_name('local_ueom_orca7.json').read_text())
        target = raw['limit']['electrolites'][spin]
        orca = dict(direct=raw['limit']['orca'][spin]['energy'])
    else:
        raw = json.loads(DATA.with_name('local_uea_orca7.json').read_text())
        target = raw['host']['0_'+spin]['canonical']
        orca = {tag: raw['external'][tag+spin.title()]['energy']
                for tag in ('RIunfiltered', 'BTzero')}
    row['archive'] = dict(energy=_max(roots.energies-target['energy'][:2]),
                          residue=_max(d.residue-target['residue'][:2]),
                          strength=_max(d.pole_strength-target['strength'][:2]))
    if max(row['archive'].values()) > 1e-7:
        raise RuntimeError('untruncated charged control disagrees')
    row['orca_delta'] = {k: (roots.energies-x[:2]).round(10).tolist() for k, x in orca.items()}


def case(name, *, full_matrix=False):
    ref, control, info = _case(name)
    cc = control if name == 'limit' else control.cc
    print(name, info, flush=True)
    info['neutral'] = _neutral(ref, cc, full_matrix or name in ('small', 'triplet'))
    print(name, 'EE', info['neutral']['limit'], flush=True)
    path, info['lambda'] = _bra(ref, cc)
    print(name, 'Lambda', [z.space.size for z in path.steps], flush=True)
    info['charged'] = _charged(ref, control, path, name == 'limit')
    if ref.cc.t2 is not None or ref.cc.l2 is not None:
        raise RuntimeError('pair solver populated global amplitudes')
    print(name, 'validated', flush=True)
    return info


def _validate(row, stored):
    for field in ('energy', 'control'):
        np.testing.assert_allclose(row[field], stored[field], atol=1e-8, rtol=0.)
    for group, fields in (('neutral', ('energy', 'residual')),
                          ('lambda', ('residual', 'lambda_error'))):
        a, b = row[group]['steps'], stored[group]['steps']
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert x['dim'] == y['dim']
            for f in fields:
                np.testing.assert_allclose(x[f], y[f], atol=1e-7, rtol=0.)
    for key, x in row['charged'].items():
        y = stored['charged'][key]
        for f in ('energy', 'residual', 'exact_residue'):
            np.testing.assert_allclose(x[f], y[f], atol=1e-7, rtol=0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--full-matrix', action='store_true',
                        help='diagonalize even the def2-SVP determinant matrix')
    args = parser.parse_args()
    data = dict(pyscf=pyscf.__version__, numpy=np.__version__, threads=lib.num_threads(),
                aux=AUX, frozen=1, rows={})
    for name in args.cases:
        result = case(name, full_matrix=args.full_matrix)
        data['rows'][name] = result
        if args.out:
            args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        else:
            _validate(result, json.loads(DATA.read_text())['rows'][name])


if __name__ == '__main__':
    main()
