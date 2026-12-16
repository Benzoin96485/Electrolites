"""ORCA 7 active occupied windows for CIS(D) and double hybrid TDA/TDDFT."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import scf

from benchmarks.dh_td import JFIT, molecule
from electrolites import cis_d, dh_td

DATA = json.loads(Path(__file__).with_name('data').joinpath('frozen_td_orca7.json').read_text())


def reference(name, control, gpu=False):
    mol = molecule(name+'-rhf-tda')
    if control == 'hf':
        mf = scf.RHF(mol)
        if gpu:
            mf = mf.to_gpu()
    else:
        model = DATA['cases'][name][control]['parent']
        jfit = JFIT if control == 'rijonx' else None
        mf = dh_td.reference(mol, model, gpu=gpu, jfit=jfit)
        mf.grids.level = 5
        mf.small_rho_cutoff = 0
    return mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=150)


def calculate(mf, name, control, tda, singlet, *, solver='auto'):
    case = DATA['cases'][name][control]
    gpu = hasattr(mf.mo_coeff, 'get')
    if gpu:
        from gpu4pyscf import tdscf
    else:
        from pyscf import tdscf
    td = mf.TDA() if tda else tdscf.rks.TDDFT(mf)
    td.singlet = singlet
    td.set(nstates=3, conv_tol=1e-9, lindep=1e-22 if gpu else 1e-20, max_cycle=150)
    start = perf_counter()
    roots = cis_d.solve_frozen(td, case['ncore'], solver=solver)
    td_s = perf_counter()-start
    start = perf_counter()
    if control == 'hf':
        a = cis_d.analyze(roots, auxbasis='def2-svp-ri')
        b = cis_d.rescale(a, DATA['scaling'][case['scaled']])
        bare = a['cis']
    else:
        doubles = 'orca7-nori' if control == 'nori' else 'coulomb'
        a = dh_td.analyze(roots, case['parent'], auxbasis='def2-svp-ri', doubles=doubles)
        b = dh_td.reweight(a, case['scaled'])
        bare = a['uncorrected']
    correction_s = perf_counter()-start
    ref = case['tda' if tda else 'td']
    subset = slice(0, 3) if singlet else slice(3, 6)
    terms = np.column_stack([a[k] for k in ('external', 'internal', 'v3', 'components')])
    delta = bare-ref['uncorrected'][subset]
    errors = dict(parent=float(max(abs(delta))),
                  terms=float(abs(terms-ref['components'][subset]).max()))
    for key, result in [('parent', a), ('scaled', b)]:
        model = case[key]
        np.testing.assert_array_equal(result['scaling'], DATA['scaling'][model])
        diff = result['excitation']-ref[model][subset]
        errors[model] = dict(excitation=float(max(abs(diff))),
                             correction=float(max(abs(diff-delta))))
    return dict(name=name, control=control, ncore=a['ncore'], singlet=singlet,
                tda=tda, solver=roots.solver_used, backend=a['backend'], td_s=td_s,
                correction_s=correction_s, root_residual=float(max(a['root_residual'])),
                min_abs_denominator=float(min(a['min_abs_denominator'])),
                uncorrected=bare.tolist(), excitation=a['excitation'].tolist(),
                scaled=b['excitation'].tolist(), terms=terms.tolist(), errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--solver', choices=['auto', 'dense', 'iterative'], default='auto')
    parser.add_argument('--control', choices=DATA['cases']['water'])
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    for name in args.names or DATA['cases']:
        for control in [args.control] if args.control else DATA['cases'][name]:
            mf = reference(name, control, args.gpu)
            for tda in ([True] if control == 'hf' else [True, False]):
                for singlet in [True, False]:
                    row = calculate(mf, name, control, tda, singlet, solver=args.solver)
                    print('RESULT', json.dumps(row, allow_nan=False), flush=True)
