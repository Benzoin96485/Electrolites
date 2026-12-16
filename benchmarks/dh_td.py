"""Global double hybrids vs matched ORCA 7 DCorr 0 and 4 calculations."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.triplet_grad import molecule, solve_response
from electrolites import cis_d, dh_td
from electrolites._population import array_module, host

DATA = json.loads(Path(__file__).with_name('data').joinpath('dh_td_orca7.json').read_text())
PARENTS = tuple(DATA['cases']['water'])


def response(mf, singlet, tda, gpu):
    if gpu:
        from gpu4pyscf import tdscf
    else:
        from pyscf import tdscf
    td = mf.TDA() if tda else tdscf.rks.TDDFT(mf)
    td.singlet = singlet
    td.nstates = 3
    return solve_response(td, tda, lindep=1e-20)


def compare(name, a):
    """Check both stages and every supported weighting for this parent."""
    case = DATA['cases'][name][a['model']]['tda' if a['tda'] else 'td']
    s = slice(0, 3) if a['singlet'] else slice(3, 6)
    parent = np.asarray(case['uncorrected'][s])
    errors = dict(parent=float(abs(parent-a['uncorrected']).max()))
    if 'components' in case:
        terms = np.column_stack([a[k] for k in ('external', 'internal', 'v3', 'components')])
        errors['terms'] = float(abs(terms-case['components'][s]).max())
    for model, ref in case['excitation'].items():
        b = dh_td.reweight(a, model)
        np.testing.assert_array_equal(b['scaling'], DATA['scaling'][model])
        errors[model] = dict(excitation=float(abs(b['excitation']-ref[s]).max()),
                             correction=float(abs(b['correction']-(ref[s]-parent)).max()))
    return errors


def projection_check(td, a):
    """Hold one full TD solution fixed and vary only its singles projection."""
    mf = td._scf
    xp = array_module(mf.mo_coeff)
    o = td.mol.nelectron//2
    gap = mf.mo_energy[None, o:]-mf.mo_energy[:o, None]
    factors = cis_d._factors(td.mol, mf.mo_coeff, a['auxbasis'], xp)
    variants = {'x': [], 'unit_plus': []}
    for w, (x, y) in zip(a['uncorrected'], td.xy):
        for tag, b in [('x', np.sqrt(2.)*x), ('unit_plus', (x+y)/xp.linalg.norm(x+y))]:
            t = cis_d._pair_terms(factors, gap, w, b, 1 if td.singlet else -1, xp, 4, 1e-8)[0]
            t = host(t)
            variants[tag].append(w+np.r_[t[:3].sum(axis=0), t[3]] @ a['scaling'])
    return variants


def run(name, model, gpu=False, level=5, projections=False):
    mol = molecule(name+'-rhf-tda')
    start = perf_counter()
    mf = dh_td.reference(mol, model, gpu=gpu)
    mf.grids.level = level
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=150)
    scf_s = perf_counter()-start
    for tda in (True, False):
        for singlet in (True, False):
            start = perf_counter()
            td = response(mf, singlet, tda, gpu)
            td_s = perf_counter()-start
            start = perf_counter()
            a = dh_td.analyze(td, model, auxbasis='def2-svp-ri')
            correction_s = perf_counter()-start
            terms = np.column_stack([a[k] for k in ('external', 'internal', 'v3', 'components')])
            row = dict(name=name, model=model, backend=a['backend'], level=level,
                       tda=tda, singlet=singlet, solver=td.solver_used,
                       scf_s=scf_s, td_s=td_s, correction_s=correction_s,
                       root_residual=float(max(a['root_residual'])),
                       min_abs_denominator=float(min(a['min_abs_denominator'])),
                       uncorrected=a['uncorrected'].tolist(), terms=terms.tolist(),
                       excitation=a['excitation'].tolist(), errors=compare(name, a))
            if projections and not tda:
                row['other_projections'] = projection_check(td, a)
            print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    parser.add_argument('--projections', action='store_true')
    parser.add_argument('--parent', choices=PARENTS)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    for name in args.names or ['water', 'h2co', 'tiocl2']:
        models = DATA['cases'][name]
        for model in [args.parent] if args.parent else models:
            if model not in models:
                parser.error(f'no {model} reference for {name}')
            run(name, model, args.gpu, args.level, args.projections)
