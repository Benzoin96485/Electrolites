"""Reoptimized spin-conserving UKS double-hybrid gradients and static dipoles."""
import argparse
from functools import partial
import json

import numpy as np

from .cis_d_grad import AUXBASIS, validate
from .triplet_grad import _polish
from .ucis_d_grad import _match, _mp2, _transitions, molecule, selection
from electrolites import dh_td, dh_td_grad

# molecule, model, response, one-based root, window, projection, doubles
CASES = {
    'global': ('nh2', 'B2PLYP', 'tda', 1, 'full', 'x+y', 'coulomb'),
    'full': ('nh2', 'B2PLYP', 'td', 3, 'full', 'x+y', 'coulomb'),
    'forward': ('nh2', 'B2PLYP', 'td', 3, 'full', 'x', 'coulomb'),
    'scaled': ('ch2', 'SCS/SOS-B2PLYP21', 'td', 2, 'full', 'x+y', 'coulomb'),
    'frozen': ('nh2', 'SCS-B2GP-PLYP21', 'td', 2, 'frozen', 'x+y', 'coulomb'),
    'core': ('ch2', 'PBE0-DH', 'tda', 1, 'core', 'x+y', 'coulomb'),
    'virtual': ('nh2', 'PBE-QIDH-ORCA7', 'td', 1, 'virtual', 'x', 'coulomb'),
    'both': ('nh2', 'SCS-PBE-QIDH', 'tda', 2, 'both', 'x+y', 'coulomb'),
    'mask': ('ch2', 'B2PLYP', 'td', 2, 'mask', 'x', 'coulomb'),
    'alpha': ('nh2', 'SOS-PBE-QIDH', 'tda', 1, 'alpha', 'x+y', 'coulomb'),
    'beta': ('nh2', 'SCS-B2GP-PLYP21', 'td', 2, 'beta', 'x+y', 'coulomb'),
    'lc': ('nh2', 'WB2PLYP', 'td', 1, 'full', 'x+y', 'coulomb'),
    'lc-mask': ('ch2', 'SOS-WB88PP86', 'td', 1, 'mask', 'x+y', 'coulomb'),
    'lc-frozen': ('ch2', 'SCS-RSX-QIDH', 'tda', 2, 'frozen', 'x', 'coulomb'),
    'nori': ('nh2', 'WB2PLYP', 'td', 1, 'full', 'x+y', 'orca7-nori'),
    'nori-gp': ('nh2', 'WB2GP-PLYP', 'tda', 1, 'full', 'x+y', 'orca7-nori'),
    'nori-mask': ('nh2', 'SCS-WPBEPP86', 'td', 2, 'mask', 'x', 'orca7-nori'),
}
LARGE = {
    'nori3': ('nh2', 'WB2PLYP', 'td', 3, 'full', 'x+y', 'orca7-nori'),
    'nori-gp3': ('nh2', 'WB2GP-PLYP', 'tda', 3, 'full', 'x+y', 'orca7-nori'),
    'dimer': ('dimer', 'SCS-B2GP-PLYP21', 'td', 2, 'frozen', 'x+y', 'coulomb'),
    'dimer-lc': ('dimer', 'WB2PLYP', 'tda', 3, 'full', 'x+y', 'orca7-nori'),
}


def solve(mol, model, tda, *, level=0, gpu=False, window='full',
          solver='dense', perturbation=None, fixed=None):
    mf = dh_td.reference(mol, model, gpu=gpu)
    if gpu:
        import cupy as xp
        from gpu4pyscf.tdscf.uks import TDDFT
    else:
        xp = np
        from pyscf.tdscf.uks import TDDFT
    mf.small_rho_cutoff = 0.
    mf.grids.level = level
    if fixed is not None:
        mf.grids.coords, mf.grids.weights = fixed
    if perturbation is not None:
        bare, op = xp.asarray(mf.get_hcore()), xp.asarray(perturbation)
        h = bare+op
        mf.get_hcore = lambda *args: h
        if op.ndim == 3:
            # Native UKS energy_elec traces out spin before contracting its
            # common hcore. Add the spin-odd energy on this benchmark object.
            base = mf.energy_elec

            def energy(dm=None, h1e=None, vhf=None):
                dm = mf.make_rdm1() if dm is None else dm
                common, two = base(dm, bare, vhf)
                return common+float(xp.sum(dm*op)), two

            mf.energy_elec = energy
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('UKS failed')
    _polish(mf)
    td = mf.TDA() if tda else TDDFT(mf)
    td.set(nstates=3, conv_tol=1.e-10, lindep=1.e-18, max_cycle=150)
    return dh_td.solve_window(td, solver=solver, **selection(mol, window))


def energies(td, index, *, model, auxbasis, projection, doubles, determinant):
    """Separate PySCF RI-UMP2 with one of two independent excitation controls."""
    if determinant:
        from .td_window_fci import determinants
        scale = dh_td._model(model, doubles)[2]
        rs = dh_td._settings(td, model, projection, doubles)[-1]
        w = float(td.e[index])
        d = np.asarray(determinants(td, index, auxbasis, nonunit=True, projection=projection,
                                    rs=rs)) @ scale
    else:
        r = dh_td.analyze(td, model, auxbasis=auxbasis, projection=projection, doubles=doubles)
        scale, w, d = r['scaling'], r['uncorrected'][index], r['correction'][index]
    e0 = float(td._scf.e_tot)
    mp2 = _mp2(td, auxbasis) @ scale[:2]
    ground, excitation = e0+mp2, w+d
    return np.array([ground+excitation, ground, excitation, e0, mp2, w, d])


def options(case):
    if case in dh_td.MODELS:
        return 'nh2', case, 'td', 1, 'full', 'x+y', 'coulomb'
    return LARGE[case] if case in LARGE else CASES[case]


def check(case, *, basis=None, auxbasis=AUXBASIS, level=0, gpu=False, all_axes=False,
          solver='dense', step=.00025, fixed_grid=False, determinant=False, directions=None):
    name, model, mode, state, window, projection, doubles = options(case)
    if basis is None:
        basis = 'def2-svp' if case in LARGE else '6-31g'
    if determinant and (gpu or basis.lower() != 'sto-3g' or name not in ('nh2', 'ch2')):
        raise ValueError('use the determinant control for small CPU STO-3G cases')
    mol = molecule(name, basis)
    build = partial(solve, model=model, tda=mode == 'tda', window=window,
                    level=level, gpu=gpu, solver=solver)
    td = build(mol)
    opts = dict(model=model, auxbasis=auxbasis, projection=projection, doubles=doubles)
    result = dh_td_grad.analyze(td, state=state, decompose=True, block_size=2,
                                grid_response=not fixed_grid, **opts)
    if fixed_grid:
        grids = td._scf.grids
        build = partial(build, fixed=(grids.coords, grids.weights))
    evaluator = partial(energies, determinant=determinant, **opts)
    return validate(td, result, build, evaluator, case=case, step=step,
                    all_axes=all_axes or directions is not None, directions=directions,
                    expand=_transitions, match=_match)


def p86_probe(step=.00025, level=0):
    """Locate the PZ81 join in the STO-3G nori-mask finite differences."""
    from pyscf.dft import numint
    name, model, _, _, window, _, _ = options('nori-mask')
    mol = molecule(name, 'sto-3g')
    rng = np.random.default_rng(6563)
    v = rng.normal(size=mol.natm*3)
    v = v.reshape(-1, 3)/np.linalg.norm(v)
    op = -mol.intor_symmetric('int1e_r', comp=3)[2]
    for axis in ('direction', 'field_z'):
        for scale in (0., -1., -.5, .5, 1.):
            h = scale*step
            m = mol.set_geom_(mol.atom_coords()+h*v, unit='Bohr', inplace=False) if axis == 'direction' else mol
            pert = None if axis == 'direction' else (h/10)*op
            td = solve(m, model, False, level=level, window=window, perturbation=pert)
            mf = td._scf
            ao = numint.eval_ao(m, mf.grids.coords, deriv=1)
            rho = np.stack([numint.eval_rho(m, ao, dm, xctype='GGA') for dm in mf.make_rdm1()])
            total = rho[:, 0].sum(axis=0)
            index = int(np.argmin(abs(total-3/(4*np.pi))))
            rs = float((3/(4*np.pi*total[index]))**(1/3))
            jumps = {}
            for code in ('GGA_C_P86', 'LDA_C_PZ', 'GGA_X_ITYH_PBE'):
                values = []
                for eps in (-1.e-12, 1.e-12):
                    one = rho[:, :, index:index+1].copy()
                    one[:, 0] *= (1.+eps)*rs**3
                    raw = one[:, 0] if code == 'LDA_C_PZ' else one
                    values.append(mf._numint.eval_xc_eff(code, raw, deriv=1, spin=1)[0].item())
                jumps[code] = float((values[1]-values[0])*total[index]*mf.grids.weights[index])
            yield dict(axis=axis, scale=scale, energy=float(mf.e_tot), index=index,
                       coords=mf.grids.coords[index].tolist(), rs=rs, jumps=jumps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--all', action='store_true', help='All Cartesian axes and fields')
    parser.add_argument('--axis', action='append', help='Select axes, e.g. 0x, 1z, field_y, spin')
    parser.add_argument('--p86-probe', action='store_true')
    parser.add_argument('--models', action='store_true', help='Full TD on the first NH2 root of every model')
    parser.add_argument('--fixed-grid', action='store_true')
    parser.add_argument('--determinant', action='store_true')
    parser.add_argument('--basis')
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--step', type=float, default=.00025)
    parser.add_argument('--solver', choices=('dense', 'iterative', 'auto'), default='dense')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.p86_probe:
        for row in p86_probe(step=args.step, level=args.level):
            print(json.dumps(row, allow_nan=False), flush=True)
        raise SystemExit
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    for case in args.cases or (dh_td.MODELS if args.models else CASES):
        row = check(case, basis=args.basis, level=args.level, gpu=args.gpu, all_axes=args.all,
                    solver=args.solver, step=args.step, fixed_grid=args.fixed_grid,
                    determinant=args.determinant, directions=args.axis)
        print(json.dumps(row, allow_nan=False), flush=True)
