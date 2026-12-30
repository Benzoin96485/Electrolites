"""High-spin fragment triples, complete reconverged differences and canonical controls."""
import argparse
from copy import copy
from functools import partial
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks import dlpno_fragment_field as fields
from benchmarks import dlpno_fragment_gradient as rhf
from benchmarks import dlpno_fragment_triples as spatial
from benchmarks import dlpno_fragment_ucc as high_spin
from electrolites import dlpno_field


EXPANDED = ('full', 'compact', 'exclude')
MIXED = ('mixed', 'close', 'triplet', 'frozen', 'screen', 'off', 'near', 'cut', 'tail')
STEPS = dict(spatial.STEPS, spin=spatial.STEPS['ao'])


def problem(case, kind='rohf'):
    if case in EXPANDED or case == 'near':
        mol, opts = high_spin.problem('near' if case == 'near' else 'full')
        if case in ('compact', 'exclude'):
            mol = gto.M(atom=';'.join(spatial.CLOSE.split(';')[:5]), spin=1,
                        basis='def2-svp', verbose=0)
            opts.update(fragments=[[0, 1], [2, 3], [4]])
            if case == 'exclude':
                opts['no_triples_fragments'] = [0, 1]
        opts.update(T_CUT_TNO_PRE=0., T_CUT_TNO=0., T_CUT_TRIPLES_WEAK=0.,
                    T_CUT_MKN_TRIPLES=0., T_CUT_DO_TRIPLES=0.,
                    T_CUT_MKN_TRIPLES_PRE=0., T_CUT_DO_TRIPLES_PRE=0.,
                    T_CUT_TNO_STRONG_SCALE=1., T_CUT_TNO_WEAK_SCALE=1.)
    elif case in MIXED:
        mol, opts = high_spin.problem('triplet' if case == 'triplet' else 'doublet')
        if case in ('close', 'cut'):
            mol = gto.M(atom=';'.join(spatial.CLOSE.split(';')[:5]), spin=1,
                        basis='def2-svp', verbose=0)
        if case != 'tail':
            opts['pair_levels'].pop((0, 2), None)
        if case == 'frozen':
            mol = gto.M(atom='C 0 0 0; H .12 .055 1.08; H .84 .13 -.72', spin=2,
                        basis='def2-svp', verbose=0)
            opts.update(fragments=[[0], [1], [2]], frozen_core=True, pair_levels={})
        if case == 'triplet':
            opts['pair_levels'].pop((1, 2), None)
        if case == 'off':
            opts.update(no_triples_fragments=[0, 1, 2])
        opts.update(T_CUT_TNO_PRE=3.e-5, T_CUT_TNO=1.e-5, MIN_TNOS=2,
                    T_CUT_TRIPLES_WEAK=1. if case == 'screen' else 1.e-8,
                    T_CUT_TNO_STRONG_SCALE=1.5, T_CUT_TNO_WEAK_SCALE=4.)
    else:
        raise ValueError(case)
    if kind == 'qro':
        opts.update(qro_fock='spin_blocks')
    opts.update(TRIPLES_MAX_WEAK_PAIRS=2, F_CUT_T=.09 if case == 'cut' else 1.e-12,
                T_CUT_ITER=0., E_CONVERGENCE=1.e-12, R_CONVERGENCE=1.e-11, MAXITER=220)
    return mol, opts


def solve(mol, opts, *, kind, level, **settings):
    return fields.solve(mol, opts, kind=kind, level='ccsd', triples=level, **settings)


def canonical(s):
    """No localization, PNO, TNO or occupied coupling cuts in PySCF."""
    return fields.canonical(s, 'ccsd', s.auxbasis, triples=True)


def spin_terms(s):
    """Isolate the disconnected Fov contribution with all amplitudes fixed.

    This diagnostic requires the host energy and identical fine and
    iterative spaces. The full virtual examples have no discarded terms.
    """
    alternate = copy(s)
    alternate._f_ov = lambda p, occ: np.zeros_like(s._f_ov(p, occ))
    result = {}
    for spatial_id, key in s.sot:
        w, v, denom = s._wv(spatial_id, *key)
        _, v0, _ = alternate._wv(spatial_id, *key)
        sector = ''.join(sorted('AB'[s.so[i][1]] for i in key))
        terms = result.setdefault(sector, np.zeros(3))
        u = w/denom
        t = s.T3[key] if s.triples in ('t1', 't') else u
        terms[0] += np.sum(u*(w+v))/6.
        terms[1] += np.sum(t*(w+v))/6.
        terms[2] += np.sum(t*(v-v0))/6.
    if not np.allclose(sum(result.values())[:2], [s.e['t0'], s.e['t']], atol=1.e-13, rtol=0.):
        raise RuntimeError('Spin sums do not close the two expanded energies')
    return {k: v.tolist() for k, v in result.items()}


def compare_archive(report, archive):
    """Native minus analytic values in the expanded examples."""
    rows = json.loads(Path(archive).read_text())
    row, = [r for r in rows if all(r[k] == report[k] for k in ('case', 'kind', 'level'))]
    total, triples = report['energies'][:2]
    native = row['center']
    dt = native['t']-triples
    result = dict(ccsd=native['energy']-total-dt, triples=dt)
    for mode in ('geometry', 'electric'):
        if mode in report['comparisons']:
            exact = report['comparisons'][mode]['analytical'][:2]
            result[mode] = (np.array(row[mode]['extrapolation'])-exact).tolist()
    if 'spin_terms' in report:
        result['without_fov'] = dt+sum(t[2] for t in report['spin_terms'].values())
        if 'spin_terms' in native:
            result['sectors'] = {k: (np.array(v)-report['spin_terms'][k][:2]).tolist()
                                 for k, v in native['spin_terms'].items()}
    return result


def derivatives(parent, opts, keys, mode, steps, *, compare=False, driver='cpu'):
    kind = fields.solver(parent).reference
    return spatial.derivatives(parent, opts, keys, mode, steps, compare=compare, driver=driver,
                               solve_parent=partial(solve, kind=kind), canonical_control=canonical)


def check(case, kind, level, driver, *, components=False, compare=False, modes=tuple(STEPS)):
    if compare and (case not in ('full', 'compact') or level != 't1'):
        raise ValueError('Canonical comparison requires complete iterative triples')
    mol, opts = problem(case, kind)
    parent = solve(mol, opts, kind=kind, level=level, driver=driver)
    s = fields.solver(parent)
    plan = s.fragment_plan
    sig = rhf.topology(s)
    keys = spatial.targets(plan)
    if not components:
        keys = keys[:2]
    settings = dict(backend='cupy' if driver == 'gpu' else 'numpy',
                    integral_backend='local', ri_backend=driver)
    values = spatial.energies(parent, keys)
    report = dict(case=case, kind=kind, driver=driver, level=level,
                  targets=keys, energies=values.tolist(), ncore=int(s.ncore),
                  labels=list(map(int, plan.lmo_fragments)),
                  ranks={k: v.tolist() for k, v in plan.tno_ranks.items()},
                  pno_ranks=list(map(int, sig['ranks'])),
                  spatial=len(s.trip), spin=len(s.sot),
                  links=sum(map(len, sig.get('triple_links', ()))), comparisons={})
    if compare:
        report['canonical_energy_error'] = (values[:2]-canonical(s)).tolist()
    if driver == 'cpu' and case in EXPANDED:
        report['spin_terms'] = spin_terms(s)
    if 'geometry' in modes:
        adj = parent.nuc_grad_method(**settings)
        total = adj.kernel()
        grads = [total[[2]]]
        for name, key in keys[1:]:
            grads.append(adj.triple_kernel(key, term=None if name == 'triples' else name,
                                           atmlst=[2]))
        report.update(gradient=total.tolist(), translation=float(np.max(abs(total.sum(axis=0)))),
                      torque=float(np.max(abs(np.cross(mol.atom_coords(), total).sum(axis=0)))))
        if components:
            pair = adj.fragment_kernel(atmlst=[2])
            ref = adj.fragment_kernel(atmlst=[2], term='reference')
            report['gradient_ledger_error'] = float(np.max(abs(grads[0]-ref-pair-grads[1])))
    if any(k != 'geometry' for k in modes):
        density = [dlpno_field.kernel(parent, term=t, triple=k, **settings) for t, k in keys]
        dense = dlpno_field.kernel(parent, integral_backend='dense')
        report.update(energy_error=float(np.max(abs([d.energy for d in density]-values))),
                      electron_error=float(max(np.max(abs(d.diagnostics['electron_error']))
                                               for d in density)),
                      dense_error=float(np.max(abs(dense.spin_dm-density[0].spin_dm))),
                      dipole=density[0].dipole().tolist())
        if components:
            pair = dlpno_field.kernel(parent, term='pairs', **settings)
            ref = dlpno_field.kernel(parent, term='reference', **settings)
            residual = density[0].spin_dm-ref.spin_dm-pair.spin_dm-density[1].spin_dm
            report['density_ledger_error'] = float(np.max(abs(residual)))
    for mode in modes:
        if mode == 'geometry':
            exact = np.stack(grads)[:, 0] @ spatial.direction(mol)[2]
        else:
            v, _, axis = fields.perturbation(mol, mode)
            exact = np.array([d.dipole() @ axis if mode == 'electric'
                              else d.contract(v, spin=mode == 'spin') for d in density])
        if compare:
            exact = np.concatenate((exact, exact[:2]))
        steps = STEPS[mode]
        if mode == 'geometry' and case in ('close', 'cut'):
            # +0.0008 bohr increases the (0,1,2) ROHF prescreen TNO rank.
            steps = tuple(h*.5 for h in steps)
        fd = derivatives(parent, opts, keys, mode, steps, compare=compare, driver=driver)
        slopes = np.stack([v for _, v in fd])
        report['comparisons'][mode] = dict(
            analytical=exact.tolist(), steps=steps, errors=(slopes-exact).tolist(),
            richardson=((4*slopes[1:]-slopes[:-1])/3-exact).tolist())
    if rhf.topology(s) != sig:
        raise RuntimeError('The response mutated the parent selection')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=EXPANDED+MIXED)
    parser.add_argument('--kind', choices=('rohf', 'qro'), default='rohf')
    parser.add_argument('--level', choices=('t0', 't1'), default='t1')
    parser.add_argument('--driver', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--modes', nargs='+', choices=tuple(STEPS), default=tuple(STEPS))
    parser.add_argument('--components', action='store_true')
    parser.add_argument('--canonical', action='store_true')
    parser.add_argument('--orca-archive', type=Path, help='compare to the saved ORCA energy differences')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = check(args.case, args.kind, args.level, args.driver, components=args.components,
                   compare=args.canonical, modes=args.modes)
    if args.orca_archive:
        report['native_minus_model'] = compare_archive(report, args.orca_archive)
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
