"""Reoptimized double-hybrid TD gradients, permanent moments and density probes."""
import argparse
from functools import partial
import json

import numpy as np
from pyscf import gto

from .cis_d_grad import AUXBASIS, _mp2, validate
from .cis_d import DATA
from .td_window_grad import ATOMS, TRIMER, selection
from .triplet_grad import _polish
from electrolites import dh_td, dh_td_grad, td_window_grad

# model, TDA/full, spin and root, window, projection, doubles
CASES = {
    'global': ('B2PLYP', 'tda', 's1', 'full', 'x+y', 'coulomb'),
    'triplet': ('SCS/SOS-B2PLYP21', 'td', 't1', 'full', 'x+y', 'coulomb'),
    'frozen': ('SCS-B2GP-PLYP21', 'td', 's2', 'frozen', 'x+y', 'coulomb'),
    'core': ('PBE0-DH', 'tda', 't1', 'core', 'x+y', 'coulomb'),
    'virtual': ('PBE-QIDH-ORCA7', 'td', 's1', 'virtual', 'x', 'coulomb'),
    'both': ('SCS-PBE-QIDH', 'tda', 's2', 'both', 'x+y', 'coulomb'),
    'mask': ('B2PLYP', 'td', 't2', 'mask', 'x', 'coulomb'),
    'lc': ('WB2PLYP', 'td', 's1', 'full', 'x+y', 'coulomb'),
    'lc-mask': ('SOS-WB88PP86', 'td', 't1', 'mask', 'x+y', 'coulomb'),
    'lc-frozen': ('SCS-RSX-QIDH', 'tda', 's2', 'frozen', 'x', 'coulomb'),
    'nori': ('WB2PLYP', 'td', 't1', 'full', 'x+y', 'orca7-nori'),
    'nori-gp': ('WB2GP-PLYP', 'tda', 's1', 'full', 'x+y', 'orca7-nori'),
    'nori-mask': ('SCS-WPBEPP86', 'td', 's2', 'mask', 'x', 'orca7-nori'),
}


# Additional larger systems using def2-SVP, supplied explicitly on the CLI.
_H2CO = DATA['cases']['h2co']['input'].split('* xyz 0 1\n')[1].split('\n*')[0]
LARGE = {
    'trimer': (TRIMER, CASES['frozen']),
    'h2co-global': (_H2CO, ('B2PLYP', 'td', 's3', 'full', 'x+y', 'coulomb')),
    'h2co-lc': (_H2CO, ('WB2PLYP', 'tda', 's3', 'full', 'x+y', 'orca7-nori')),
}


def solve(mol, model, tda, singlet, *, level=0, gpu=False, window='full',
          solver='dense', perturbation=None, fixed=None, start=(1.e-12, 1.e-9)):
    """Build a fresh hybrid reference and projected root set."""
    mf = dh_td.reference(mol, model, gpu=gpu)
    xp = np
    if gpu:
        import cupy as xp
        from gpu4pyscf.tdscf.rks import TDDFT
    else:
        from pyscf.tdscf.rks import TDDFT
    mf.small_rho_cutoff = 0.
    mf.grids.level = level
    if fixed is not None:
        mf.grids.coords, mf.grids.weights = fixed
    if perturbation is not None:
        h = xp.asarray(mf.get_hcore())+xp.asarray(perturbation)
        mf.get_hcore = lambda *args: h
    # The final commutator tolerance is identical for all systems.
    mf.run(conv_tol=start[0], conv_tol_grad=start[1], max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    _polish(mf)
    td = mf.TDA() if tda else TDDFT(mf)
    td.set(singlet=singlet, nstates=3, conv_tol=1.e-9, lindep=1.e-18, max_cycle=150)
    options = {} if window == 'full' else selection(window)
    return td_window_grad.solve_window(td, solver=solver, **options)


def energies(td, index, *, model, projection, doubles, auxbasis, parts):
    """Independent vertical correction plus PySCF's separate RI-MP2 kernel."""
    r = dh_td.analyze(td, model, projection=projection, doubles=doubles, auxbasis=auxbasis)
    scale = r['scaling'][:2]
    e0 = float(td._scf.e_tot)
    mp2 = _mp2(td, auxbasis) @ scale
    ground, excitation = e0+mp2, r['excitation'][index]
    values = [ground+excitation, ground, excitation]
    if parts:
        values.extend([e0, mp2, r['uncorrected'][index], r['correction'][index]])
    return np.array(values)


def check(case, *, basis=None, atom=None, auxbasis=AUXBASIS, level=0,
          gpu=False, all_axes=False, solver='dense', step=.00025, parts=True,
          fixed_grid=False):
    if case in LARGE:
        atoms, options = LARGE[case]
    else:
        atoms = ATOMS['water']
        options = (case, 'td', 's1', 'full', 'x+y', 'coulomb') if case in dh_td.MODELS else CASES[case]
    model, mode, root, window, projection, doubles = options
    if basis is None:
        basis = 'def2-svp' if case in LARGE else '6-31g'
    mol = gto.M(atom=atoms if atom is None else atom, basis=basis, verbose=0)
    build = partial(solve, model=model, tda=mode == 'tda', singlet=root[0] == 's',
                    window=window, level=level, gpu=gpu, solver=solver,
                    start=(1.e-11, 1.e-8) if case in LARGE else (1.e-12, 1.e-9))
    td = build(mol)
    options = dict(model=model, projection=projection, doubles=doubles, auxbasis=auxbasis)
    r = dh_td_grad.analyze(td, state=int(root[1:]), decompose=parts, block_size=2,
                           grid_response=not fixed_grid, **options)
    if fixed_grid:
        grids = td._scf.grids
        build = partial(build, fixed=(grids.coords, grids.weights))
    evaluator = partial(energies, parts=parts, **options)
    return validate(td, r, build, evaluator, case=case, step=step, all_axes=all_axes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--models', action='store_true', help='Test each model on the first full singlet')
    parser.add_argument('--all', action='store_true', help='All nuclear and field axes')
    parser.add_argument('--fixed-grid', action='store_true')
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--step', type=float, default=.00025)
    parser.add_argument('--solver', choices=('dense', 'iterative'), default='dense')
    parser.add_argument('cases', nargs='*', help='Case or model names, including trimer, h2co-global and h2co-lc')
    args = parser.parse_args()
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    for name in args.cases or (dh_td.MODELS if args.models else CASES):
        row = check(name, gpu=args.gpu, level=args.level, all_axes=args.all,
                    solver=args.solver, step=args.step, fixed_grid=args.fixed_grid)
        print(json.dumps(row, allow_nan=False), flush=True)
