"""Rebuild canonical windows after geometry and one-electron perturbations."""
import argparse
from copy import copy
from functools import partial
import json

import numpy as np
from pyscf import dft, gto, scf

from .tda_cpcm import ATOMS, METHODS
from .triplet_cpcm import differences
from .triplet_grad import _polish
from electrolites import td_window_grad
from electrolites._population import host

# Asymmetric geometry, 798 pairs after freezing one core in def2-SVP.
TRIMER = """O 0 0 0
H .10 .75 .52
H 0 -.78 .60
O .3 2.5 1.7
H .95 2.7 1.05
H .37 2.77 2.61
O 2.1 2.9 -.65
H 1.65 2.07 -.70
H 2.98 2.80 -.32"""
LARGE = ('frozen-hf-s1-td-vac', 'frozen-hf-t1-tda-vac')
CASES = (
    'frozen-hf-s1-tda-vac', 'core-hf-s1-td-vac', 'virtual-hf-t1-tda-vac',
    'both-hf-t2-td-vac', 'mask-hf-s1-td-vac', 'mask-hf-t1-tda-vac',
    'core-pbe0-s1-tda-vac', 'virtual-cam-t1-td-vac', 'mask-pbe0-s2-td-vac',
    'mask-tpssh-t1-tda-vac', 'mask-hf-s1-td-opt', 'both-hf-t1-tda-eq',
    'virtual-pbe0-s1-tda-eq', 'core-pbe0-t1-td-opt',
    'mask-pbe-s1-td-vac', 'both-vwn-t1-td-eq',
)


def selection(window):
    if window == 'mask':
        return dict(occupied=[4, 2, 1, 3], virtual=[5, 9, 8, 7, 6],
                    pair_mask=np.array([[1, 0, 1, 1, 0], [0, 0, 0, 0, 0],
                                        [0, 1, 0, 1, 0], [1, 1, 0, 0, 1]], bool))
    return dict(orbwin={'frozen': (1, -1, -1, -1), 'core': (0, 0, -1, -1),
                        'virtual': (0, -1, -1, 8), 'both': (2, 3, 6, 10)}[window])


def solve(mol, method, singlet, tda, regime='vac', *, gpu=False, level=1, perturbation=None,
          window='mask', solver='dense', point=False):
    """Independent SCF and response solves, without gradient code."""
    mf = scf.RHF(mol) if method == 'hf' else dft.RKS(mol, xc=METHODS[method])
    xp = np
    if gpu:
        import cupy as xp
        from gpu4pyscf import solvent, tdscf  # noqa: F401
        mf = mf.to_gpu()
    if method != 'hf':
        mf.grids.level = level
        mf.small_rho_cutoff = 0.
    if perturbation is not None:
        h = xp.asarray(mf.get_hcore()) + xp.asarray(perturbation)
        mf.get_hcore = lambda *args: h
    if point and regime == 'vac':
        raise ValueError('point potentials require C-PCM')
    if regime != 'vac':
        opts = dict(eps=80.151, lebedev_order=11, surface_discretization_method='ISWIG')
        if point:
            from electrolites import td_point_potential
            mf = td_point_potential.attach(mf, **opts)
        else:
            mf = mf.PCM()
            mf.with_solvent.set(**opts)
    # The trimer on GPU can stall in ordinary DIIS at a much tighter
    # threshold. In every case follow with the same 2e-13 commutator test.
    tight = not (gpu and mol.natm > 3)
    mf.run(conv_tol=1.e-12 if tight else 1.e-10,
           conv_tol_grad=1.e-9 if tight else 1.e-7, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    _polish(mf)
    if not tda and method != 'hf':
        # For a pure functional the driver's default action may be Casida's
        # squared equation. Project the two-channel action throughout.
        if gpu:
            from gpu4pyscf.solvent.tdscf.pcm import make_tdscf_object as wrap
            from gpu4pyscf.tdscf.rks import TDDFT
        else:
            from pyscf.solvent._attach_solvent import _for_tdscf as wrap
            from pyscf.tdscf.rks import TDDFT
        td = TDDFT(mf)
        if regime != 'vac':
            td = wrap(td, equilibrium_solvation=regime == 'eq')
            if point:
                td = td_point_potential._protect_td(td)
    else:
        driver = mf.TDA if tda else mf.TDHF
        td = driver() if regime == 'vac' else driver(equilibrium_solvation=regime == 'eq')
    if regime == 'opt':
        td.with_solvent.eps = 1.3328**2
        td.with_solvent.build()
    td.set(singlet=singlet, nstates=3, conv_tol=1.e-9, lindep=1.e-18, max_cycle=150)
    options = selection(window) if isinstance(window, str) else dict(orbwin=window)
    return td_window_grad.solve_window(td, solver=solver, **options)


def _for_matching(roots):
    """Expand directly from absolute MO lists, independently of the gradient."""
    td = copy(roots._td)
    no = td.mol.nelectron//2
    nv = td.mol.nao-no
    idx = np.ix_(roots.occupied, np.asarray(roots.virtual)-no)

    def expand(a):
        full = np.zeros((no, nv))
        full[idx] = host(a)
        return full

    td.xy = [(expand(x), 0 if np.isscalar(y) else expand(y)) for x, y in roots.xy]
    td.e, td.converged = roots.e, roots.converged
    return td


def check(name, *, basis='6-31g', gpu=False, level=1, fd='direction', field=True,
          solver='dense', step=.0005, point=False, trimer=False):
    window, method, target, approx, regime = name.split('-')
    mol = gto.M(atom=TRIMER if trimer else ATOMS['water'], basis=basis, verbose=0)
    build = partial(solve, method=method, singlet=target[0] == 's', tda=approx == 'tda',
                    regime=regime, gpu=gpu, level=level, window=window, solver=solver,
                    point=point)
    roots = build(mol)
    state = int(target[1:])
    result = td_window_grad.analyze(roots, state)
    checks = differences(_for_matching(roots), result, lambda m, **kw: _for_matching(build(m, **kw)),
                         fd=fd, field=field, step=step)
    out = {k: v for k, v in result.items() if k not in
           ('cpcm', 'grid_gradient', 'gradient', 'pair_mask', 'density', 'difference')}
    out.update(name=name, checks=checks, point=point, basis=basis, level=level, trimer=trimer,
               solver=roots.solver_used,
               gradient=result['gradient'].tolist(),
               y_norm=float(np.linalg.norm(host(roots.xy[state-1][1]))),
               translation=float(abs(result['gradient'].sum(axis=0)).max()))
    return out


def compare(path, *, gpu=False, level=3, solver='dense'):
    from .td_window_grad_orca import molecule, replay
    data = json.loads(path.read_text())
    for row in replay(data):
        window, method, target, approx = row['name'].replace('/', '-').split('-')
        mol = molecule(window)
        ref = data['cases'][row['name']]
        roots = solve(mol, method, target[0] == 's', approx.endswith('tda'), level=level,
                      gpu=gpu, window=ref['orbwin'], solver=solver)
        result = td_window_grad.analyze(roots, int(target[1:]))
        g = result['gradient'].ravel()
        yield dict(**row, excitation_error=result['excitation']-ref['excitation'],
                   engrad_error=float(abs(g-ref['gradient']).max()),
                   fd_error=float(g[data['axis']]-row['fd']), gradient=g.tolist(),
                   occupied_response=result['occupied_response_norm'],
                   virtual_response=result['virtual_response_norm'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--level', type=int)
    parser.add_argument('--basis')
    parser.add_argument('--fd', choices=['direction', 'axis', 'all', 'none'], default='direction')
    parser.add_argument('--step', type=float, default=.0005)
    parser.add_argument('--solver', choices=['auto', 'dense', 'iterative'], default='auto')
    parser.add_argument('--point', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--orca', action='store_true')
    group.add_argument('--trimer', action='store_true')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    if args.orca:
        from .td_window_grad_orca import ARCHIVE
        for result in compare(ARCHIVE, gpu=args.gpu, solver=args.solver,
                              level=3 if args.level is None else args.level):
            print(json.dumps(result, allow_nan=False), flush=True)
    else:
        basis = args.basis or ('def2-svp' if args.trimer else '6-31g')
        for name in args.names or (LARGE if args.trimer else CASES):
            result = check(name, gpu=args.gpu, basis=basis, fd=args.fd, solver=args.solver,
                           trimer=args.trimer,
                           level=1 if args.level is None else args.level, step=args.step, point=args.point)
            print(json.dumps(result, allow_nan=False), flush=True)
