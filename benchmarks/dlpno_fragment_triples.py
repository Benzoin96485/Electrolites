"""Analytic RHF fragment triples against fresh energies at displaced inputs."""
import argparse
from copy import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import cc, gto, scf

from benchmarks import dlpno_fragment_field as fields
from benchmarks import dlpno_fragment_gradient as rhf
from electrolites import dlpno_field


CLOSE = ('H 0 0 0; H .075 .103 .758; H .31 1.1 1.15; H 1.01 1.31 .92; '
         'H -.2 .14 2.0; H .30 -.04 2.60')
EXPANDED = ('full', 'trimer', 'exclude', 'compact', 'lih')
MIXED = ('mixed', 'close', 'screen', 'off', 'distant', 'gross', 'cut')
STEPS = dict(geometry=(8.e-4, 4.e-4, 2.e-4), electric=(2.e-4, 1.e-4, 5.e-5),
             ao=(4.e-4, 2.e-4, 1.e-4))


def contraction_check(rank=13, repeats=3):
    """Compare the planned CPU tangent contractions with the original sums."""
    from electrolites.dlpno.dual import Dual, einsum
    from electrolites.dlpno.fragment_triples import contract
    rng = np.random.default_rng(117)

    def draw(shape):
        return Dual(*(rng.normal(size=shape)/np.sqrt(rank) for _ in range(2)))

    s = draw((rank, rank))
    q = draw((3*rank, rank, rank))
    examples = {'aA,bB,cC,ABC->abc': (s, s, s, draw((rank,)*3)),
                'qac,cd,qbd->ab': (q, draw((rank, rank)), q)}
    result = {}
    for spec, xs in examples.items():
        timings = []
        for fn in (einsum, contract):
            trials = []
            for _ in range(repeats):
                start = perf_counter()
                value = fn(spec, *xs)
                trials.append(perf_counter()-start)
            timings.append(float(np.median(trials)))
            if fn is einsum:
                original = value
        result[spec] = dict(original_seconds=timings[0], planned_seconds=timings[1],
                            primal=float(np.max(abs(value.v-original.v))),
                            tangent=float(np.max(abs(value.d-original.d))))
    return result


def problem(case):
    if case in EXPANDED:
        mol, opts = fields.problem('full', 'rhf', 'ccsd')
        if case == 'lih':
            mol = gto.M(atom='H 0 0 0; H .075 .103 .758; Li .22 .6 2.53; H 1.3 .2 3.63',
                        basis='def2-svp', verbose=0)
            opts.update(fragments=[[0, 1], [2, 3]], frozen_core=True)
        elif case != 'full':
            mol = gto.M(atom=CLOSE if case == 'compact' else rhf.TRIMER, basis='def2-svp', verbose=0)
            opts.update(fragments=[[0, 1], [2, 3], [4, 5]])
            if case == 'exclude':
                opts['no_triples_fragments'] = [0, 1]
        opts.update(T_CUT_MKN_TRIPLES=0., T_CUT_DO_TRIPLES=0., T_CUT_MKN_TRIPLES_PRE=0.,
                    T_CUT_DO_TRIPLES_PRE=0., T_CUT_TNO=0., T_CUT_TNO_PRE=0.,
                    T_CUT_TRIPLES_WEAK=0., T_CUT_TNO_WEAK_SCALE=1., T_CUT_TNO_STRONG_SCALE=1.)
    elif case in MIXED:
        mol, opts = rhf.problem('ccsd')
        if case in ('close', 'cut'):
            mol = gto.M(atom=CLOSE, basis='def2-svp', verbose=0)
        if case != 'distant':
            opts['pair_levels'] = {k: v for k, v in opts['pair_levels'].items() if k != (0, 2)}
        opts.update(T_CUT_TNO_PRE=3.e-5, T_CUT_TNO=1.e-5, MIN_TNOS=2, TRIPLES_MAX_WEAK_PAIRS=2,
                    T_CUT_TRIPLES_WEAK=1. if case == 'screen' else 1.e-8,
                    T_CUT_TNO_STRONG_SCALE=1.5, T_CUT_TNO_WEAK_SCALE=4.)
        if case == 'off':
            opts['no_triples_fragments'] = [0, 1, 2]
        if case == 'gross':
            opts['cc_convention'] = 'gross_unordered'
    else:
        raise ValueError(case)
    opts.update(E_CONVERGENCE=1.e-12, R_CONVERGENCE=1.e-11, MAXITER=220,
                T_CUT_ITER=0., F_CUT_T=.09 if case == 'cut' else 0.)
    return mol, opts


def solve(mol, opts, *, level, driver='cpu', potential=None, previous=None):
    mf = scf.RHF(mol)
    if potential is not None:
        h = mf.get_hcore()+potential
        mf.get_hcore = lambda *args: h
    mf.set(conv_tol=2.e-14, conv_tol_grad=1.e-10, max_cycle=240)
    mf.kernel(dm0=None if previous is None else previous.mf.make_rdm1())
    return rhf.from_scf(mf, opts, driver=driver, reference=previous, ccsd=True, triples=level)


def canonical(s):
    """Independent canonical density-fitted CCSD(T), with the same frozen core."""
    engine = cc.CCSD(copy(s.mf), frozen=s.orb.ncore).density_fit(auxbasis=s.auxbasis)
    engine.conv_tol, engine.conv_tol_normt, engine.max_cycle = 1.e-13, 1.e-11, 240
    engine.kernel()
    if not engine.converged:
        raise RuntimeError('Canonical CCSD did not converge')
    triples = float(engine.ccsd_t())
    return np.array([engine.e_tot+triples, triples])


def direction(mol):
    """Move atom 2 along the same normalized axis used for the field."""
    vector = np.zeros((mol.natm, 3))
    vector[2] = fields.perturbation(mol, 'electric')[2]
    return vector


def targets(plan):
    table = plan.triple_terms
    labels = sorted(set().union(*table.values()))
    return ([('total', None), ('triples', None)] + [(name, None) for name in table]
            + [('triples', key) for key in labels])


def energies(parent, requested):
    table = fields.solver(parent).fragment_plan.triple_terms
    values = []
    for term, triple in requested:
        if term == 'total':
            values.append(parent.e['tot'])
        elif term == 'triples' and triple is None:
            values.append(parent.e['t'])
        else:
            rows = table.values() if term == 'triples' else [table[term]]
            key = None if triple is None else tuple(sorted(triple))
            values.append(sum(sum(row.values()) if key is None else row.get(key, 0.)
                              for row in rows))
    return np.array(values)


def derivatives(parent, opts, requested, mode, steps, *, compare=False, driver='cpu',
                solve_parent=solve, canonical_control=canonical):
    """Rebuild all energy stages at each sign. No derivatives enter these solves."""
    s = fields.solver(parent)
    branch = rhf.topology(s)
    nuclear = 0.
    if mode == 'geometry':
        dr = direction(s.mol)
    else:
        v, nuclear, _ = fields.perturbation(s.mol, mode)
    for h in steps:
        if not np.isfinite(h) or h <= 0.:
            raise ValueError('Expected a positive displacement')
        rows = []
        for t in (h, -h):
            if mode == 'geometry':
                mol = s.mol.copy().set_geom_(s.mol.atom_coords()+t*dr, unit='Bohr')
                potential = None
            else:
                mol, potential = s.mol, t*v
            trial = solve_parent(mol, opts, level=s.triples, driver=driver, previous=s,
                                 potential=potential)
            base = fields.solver(trial)
            signature = rhf.topology(base)
            changed = [k for k, value in branch.items() if signature[k] != value]
            if changed:
                raise RuntimeError(f'{mode} at {t} changed {changed}')
            row = energies(trial, requested)
            row += t*nuclear*np.array([name == 'total' for name, _ in requested])
            if compare:
                row = np.concatenate((row, canonical_control(base)+[t*nuclear, 0.]))
            rows.append(row)
        slope = (rows[0]-rows[1])/(2*h)
        yield h, -slope if mode == 'electric' else slope


def gradient_rows(g, parts, requested):
    """Collect all terms, including ones that are empty by construction."""
    rows = []
    for term, key in requested:
        if term == 'total':
            x = g
        elif key is not None:
            x = parts.triple(key, term=None if term == 'triples' else term)
        elif term == 'triples':
            x = parts.triples
        else:
            x = sum(parts.triple_terms[term].values(), np.zeros_like(g))
        rows.append(x)
    return np.stack(rows)


def check(case, level, driver, *, components=False, compare=False, modes=tuple(STEPS)):
    if compare and (case not in ('full', 'trimer', 'compact', 'lih') or level != 't1'):
        raise ValueError('Canonical comparison requires a complete expanded iterative calculation')
    mol, opts = problem(case)
    calc = solve(mol, opts, level=level, driver=driver)
    s = fields.solver(calc)
    plan = s.fragment_plan
    keys = targets(plan)
    if not components:
        keys = keys[:2]
    signature = rhf.topology(s)
    gpu = driver == 'gpu'
    settings = dict(backend='cupy' if gpu else 'numpy', ri_backend=driver)
    values = energies(calc, keys)
    report = dict(case=case, level=level, driver=driver, targets=keys, energies=values.tolist(),
                  ncore=int(s.orb.ncore), labels=list(map(int, plan.lmo_fragments)),
                  ranks={k: v.tolist() for k, v in plan.tno_ranks.items()},
                  pno_ranks=list(map(int, signature['ranks'])),
                  links=sum(map(len, signature.get('triple_links', ()))),
                  strong=list(map(bool, signature.get('strong_triplets', ()))),
                  comparisons={})
    if compare:
        report['canonical_energy_error'] = (values[:2]-canonical(s)).tolist()
    if 'geometry' in modes:
        direct = calc.nuc_grad_method(method='direct', backend=settings['backend'])
        gd = direct.kernel([2])
        parts = direct.fragment_gradients
        rows = gradient_rows(gd, parts, keys)
        adj = calc.nuc_grad_method(method='adjoint', triples_primal_backend=driver, **settings)
        total = adj.kernel()
        error = [np.max(abs(total[[2]]-gd))]
        for i, (name, key) in enumerate(keys[1:], start=1):
            selected = adj.triple_kernel(key, atmlst=[2], term=None if name == 'triples' else name)
            error.append(np.max(abs(selected-rows[i])))
        report.update(gradient=total.tolist(), translation=float(np.max(abs(total.sum(axis=0)))),
                      torque=float(np.max(abs(np.cross(mol.atom_coords(), total).sum(axis=0)))),
                      adjoint_errors=error, ledger_error=float(np.max(abs(parts.total-gd))))
    if any(k != 'geometry' for k in modes):
        density = [dlpno_field.kernel(calc, term=t, triple=key, **settings) for t, key in keys]
        dense = dlpno_field.kernel(calc, integral_backend='dense')
        report.update(energy_error=float(np.max(abs([d.energy for d in density]-values))),
                      electron_error=float(max(np.max(abs(d.diagnostics['electron_error']))
                                               for d in density)),
                      dense_error=float(np.max(abs(dense.dm-density[0].dm))),
                      dipole=density[0].dipole().tolist())
        if components:
            pair = dlpno_field.kernel(calc, term='pairs', **settings)
            residual = density[0].dm-s.mf.make_rdm1()-pair.dm-density[1].dm
            report['density_ledger_error'] = float(np.max(abs(residual)))
    for mode in modes:
        if mode == 'geometry':
            analytical = rows[:, 0] @ direction(mol)[2]
        else:
            v, _, axis = fields.perturbation(mol, mode)
            analytical = np.array([d.dipole() @ axis if mode == 'electric' else d.contract(v)
                                   for d in density])
        expected = np.concatenate((analytical, analytical[:2])) if compare else analytical
        fd = list(derivatives(calc, opts, keys, mode, STEPS[mode], compare=compare, driver=driver))
        slopes = np.stack([v for _, v in fd])
        report['comparisons'][mode] = dict(
            analytical=expected.tolist(), steps=STEPS[mode], errors=(slopes-expected).tolist(),
            richardson=((4*slopes[1:]-slopes[:-1])/3-expected).tolist())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=EXPANDED+MIXED)
    parser.add_argument('--level', choices=('t0', 't1'), default='t1')
    parser.add_argument('--driver', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--modes', nargs='+', choices=tuple(STEPS), default=tuple(STEPS))
    parser.add_argument('--components', action='store_true')
    parser.add_argument('--canonical', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = check(args.case, args.level, args.driver, components=args.components,
                   compare=args.canonical, modes=args.modes)
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
