"""Independent AO checks for oscillator and rotatory strengths at both frequencies."""
import argparse
import json

import numpy as np
from pyscf import gto

from .triplet_grad import _polish
from electrolites import cis_d, dh_td, dh_td_strength
from electrolites._population import array_module, host

AUX = 'def2-svp-ri'
PER = 'O -.72 0 0; O .72 0 0; H -.86 .95 0; H .86 -.33 .89'
NH2 = 'N 0 0 0; H 0 .80 .62; H .05 -.79 .60'
WATER = 'O 0 0 0; H .05 .76 .60; H 0 -.81 .56'
SCS = (.333, 1.2, .43, 1.24)


def build(mol, model=None, *, gpu=False, level=1, fit='conventional', hole=None):
    if fit not in ('conventional', 'ri-j', 'ri-jk'):
        raise ValueError('unknown reference fit')
    options = dict(gpu=gpu, jfit='def2-universal-jfit' if fit == 'ri-j' else None,
                   jkfit='def2-universal-jkfit' if fit == 'ri-jk' else None)
    if model is None:
        mf = cis_d.reference(mol, **options)
    else:
        mf = dh_td.reference(mol, model, **options)
        mf.grids.level = level
        mf.small_rho_cutoff = 0.
    guess = None
    if hole is not None:
        # The peroxide cation has distinct spin-localized SCF solutions.
        # Localize the hole in the two highest neutral occupied MOs by
        # diagonalizing x. This choice is independent of the MO phases.
        if (mol.charge, mol.spin) != (1, 1) or hole not in ('left', 'right'):
            raise ValueError('choose left or right for the peroxide cation')
        neutral = mol.copy()
        neutral.charge, neutral.spin = 0, 0
        c = build(neutral, model, gpu=gpu, level=level, fit=fit).mo_coeff
        xp = array_module(c)
        occupied = c[:, :mol.nelec[0]]
        pair = occupied[:, -2:]
        x = xp.asarray(neutral.intor_symmetric('int1e_r', comp=3)[0])
        _, u = xp.linalg.eigh(pair.T @ x @ pair)
        vacancy = pair @ u[:, int(hole == 'right')]
        da = occupied @ occupied.T
        guess = xp.stack([da, da-xp.outer(vacancy, vacancy)])
    mf.set(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=180).kernel(dm0=guess)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    _polish(mf, 1.e-11)
    return mf


def solve(mf, *, tda=True, singlet=True, nroots=3, window='full', solver='dense'):
    unrestricted = host(mf.mo_occ).ndim == 2
    if tda:
        td = mf.TDA()
    else:
        if array_module(mf.mo_coeff[0]) is not np:
            from gpu4pyscf.tdscf import rks, uks
        else:
            from pyscf.tdscf import rks, uks
        td = (uks if unrestricted else rks).TDDFT(mf)
    if not unrestricted:
        td.singlet = singlet
    td.set(nstates=nroots, conv_tol=1.e-10, lindep=1.e-18, max_cycle=180)
    if window == 'native' or (window == 'frozen' and solver != 'dense'):
        # The native Davidson solvers need to stop before their residual
        # subspaces become numerically rank deficient.
        if array_module(mf.mo_coeff[0]) is np:
            td.set(conv_tol=2.e-8, lindep=1.e-14)
        else:
            td.set(conv_tol=1.e-8, lindep=1.e-22)
    if window == 'frozen':
        return cis_d.solve_frozen(td, 1, solver=solver)
    if window == 'native':
        td.kernel()
        return td
    if window == 'full':
        return cis_d.solve_window(td, solver=solver)
    if window == 'core':
        return cis_d.solve_window(td, occupied=([0], [0]) if unrestricted else [0], solver=solver)
    if window != 'mask':
        raise ValueError('unknown window')
    occupied, virtual, masks = [], [], []
    for spin, n in enumerate(mf.mol.nelec if unrestricted else mf.mol.nelec[:1]):
        i = list(range(n-1, 0, -1))
        a = list(reversed(range(n, mf.mol.nao-1)))
        keep = (np.indices((len(i), len(a))).sum(axis=0)+spin) % 3 != 1
        occupied.append(i)
        virtual.append(a)
        masks.append(keep)
    if not unrestricted:
        occupied, virtual, masks = occupied[0], virtual[0], masks[0]
    return cis_d.solve_window(td, solver=solver, occupied=occupied, virtual=virtual, pair_mask=masks)


def moments(td, point):
    """Trace the full AO transition density against three independent operators."""
    mol, mf = td.mol, td._scf
    occ = host(mf.mo_occ)
    restricted = occ.ndim == 1
    coeff = host(mf.mo_coeff)
    coeff = coeff[None] if restricted else coeff
    if getattr(td, 'occupied', None) is not None:
        occupied, virtual = td.occupied, td.virtual
        if restricted:
            occupied, virtual = (occupied,), (virtual,)
    else:
        frozen = getattr(td, 'frozen', None) or 0
        occupied = [np.flatnonzero(o)[frozen:] for o in np.atleast_2d(occ)]
        virtual = [np.flatnonzero(o == 0) for o in np.atleast_2d(occ)]

    densities = []
    for x, y in td.xy:
        density = np.zeros((mol.nao, mol.nao))
        for spin, c in enumerate(coeff):
            i, a = c[:, occupied[spin]], c[:, virtual[spin]]
            forward, backward = (x, y) if restricted else (x[spin], y[spin])
            density += i @ host(forward) @ a.T
            if not np.isscalar(backward):
                density += a @ host(backward).T @ i.T
        if restricted:
            density *= 2 if td.singlet else 0
        densities.append(density)

    with mol.with_common_orig(point):
        position = mol.intor('int1e_r', comp=3)
        angular = mol.intor('int1e_cg_irxp', comp=3)
    velocity = mol.intor('int1e_ipovlp', comp=3).transpose(0, 2, 1)
    return tuple(np.einsum('nij,kij->nk', densities, op) for op in (position, velocity, angular))


def expected(td, energies, point):
    d, p, m = moments(td, point)

    def dot(x, y):
        return (x*y).sum(axis=1)

    return dict(dipole=d, velocity=p, angular_momentum=m, f_length=2/3*energies*dot(d, d),
                f_velocity=2/3*dot(p, p)/energies, R_length=.5*dot(d, m),
                R_velocity=.5*dot(p, m)/energies)


# Each case changes one or more spin, response, projection and fit choices.
CASES = {
    'cis': dict(),
    'cis-scs': dict(window='mask', scaling=SCS),
    'triplet': dict(singlet=False, window='frozen'),
    'cis-core': dict(window='core'),
    'cis-ri-j': dict(fit='ri-j', scaling=SCS),
    'cis-ri-jk': dict(fit='ri-jk', window='mask'),
    'ucis': dict(spin=True),
    'ucis-scs': dict(spin=True, scaling=SCS, window='mask'),
    'ucis-ri-j': dict(spin=True, window='frozen', fit='ri-j'),
    'ucis-ri-jk': dict(spin=True, window='core', fit='ri-jk'),
    'tda': dict(model='B2PLYP'),
    'td': dict(model='B2PLYP', tda=False),
    'td-forward': dict(model='B2PLYP', tda=False, projection='x'),
    'td-triplet': dict(model='B2PLYP', tda=False, singlet=False),
    'td-scs': dict(model='SCS/SOS-B2PLYP21', tda=False, window='mask'),
    'td-ri-j': dict(model='B2PLYP', tda=False, fit='ri-j', window='frozen'),
    'td-ri-jk': dict(model='SCS-PBE-QIDH', tda=False, fit='ri-jk'),
    'td-lc': dict(model='WB2PLYP', tda=False, window='mask', doubles='orca7-nori'),
    'utda': dict(spin=True, model='SCS/SOS-B2PLYP21', window='mask'),
    'utd': dict(spin=True, model='B2PLYP', tda=False),
    'utd-forward': dict(spin=True, model='B2PLYP', tda=False, projection='x'),
    'utd-ri-j': dict(spin=True, model='B2PLYP', tda=False, fit='ri-j', window='mask'),
    'utd-ri-jk': dict(spin=True, model='SCS-PBE-QIDH', tda=False, fit='ri-jk', window='frozen'),
    'utd-lc': dict(spin=True, model='WB2PLYP', tda=False, doubles='orca7-nori'),
}


def prepare(case, *, gpu=False, basis='6-31g', level=0, solver='dense'):
    spec = CASES[case].copy()
    spin = spec.pop('spin', False)
    mol = gto.M(atom=NH2 if spin else WATER, basis=basis, spin=int(spin), verbose=0)
    model = spec.pop('model', None)
    mf = build(mol, model, gpu=gpu, level=level, fit=spec.pop('fit', 'conventional'))
    opts = {k: spec.pop(k) for k in ('scaling', 'projection', 'doubles') if k in spec}
    td = solve(mf, solver=solver, **spec)
    return td, dict(model=model, auxbasis=AUX, **opts)


def check(case, *, semiclassical=False, **kwargs):
    td, opts = prepare(case, **kwargs)
    return _check(case, td, opts, semiclassical)


def _check(case, td, opts, semiclassical):
    origin = [.43, -.63, .28]
    r = dh_td_strength.analyze(td, **opts, origin=origin, semiclassical=semiclassical)
    a = r['doubles_result']
    keys = ['energy', 'dipole', 'velocity', 'angular_momentum', 'f_length', 'f_velocity',
            'R_length', 'R_velocity', 'f_second_length', 'f_second_velocity']
    if semiclassical:
        keys += ['f_semiclassical', 'R_semiclassical']
    row = dict(case=case, backend=r['backend'], fit=a['parent_fit'], residual=max(r['root_residual']))
    for kind, result in (('corrected', r), ('parent', r['parent'])):
        ref = expected(td, result['energy'], origin)
        row[kind] = {k: result[k].tolist() for k in keys}
        row[kind+'_errors'] = {k: float(abs(result[k]-v).max()) for k, v in ref.items()}
    return row


def all_models(*, gpu=False, level=0, basis='6-31g', solver='dense', semiclassical=False):
    """Reuse orbitals only across models with exactly the same hybrid parent."""
    groups = {}
    for model in dh_td.MODELS:
        groups.setdefault(dh_td._MODELS[model][0], []).append(model)
    for spin in (0, 1):
        mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis=basis, verbose=0)
        for parent, models in groups.items():
            mf = build(mol, models[0], gpu=gpu, level=level)
            operators = ('coulomb', 'orca7-nori') if parent in dh_td._LC else ('coulomb',)
            for tda in (True, False):
                for channel in (('u',) if spin else ('s', 't')):
                    td = solve(mf, tda=tda, singlet=channel == 's', solver=solver)
                    for model in models:
                        for doubles in operators:
                            mode = 'tda' if tda else 'td'
                            case = f'{model}-{mode}-{channel}-{doubles}'
                            opts = dict(model=model, auxbasis=AUX, doubles=doubles)
                            yield _check(case, td, opts, semiclassical)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--solver', choices=('dense', 'iterative', 'auto'), default='dense')
    parser.add_argument('--semiclassical', action='store_true')
    parser.add_argument('--all-models', action='store_true')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.fast_jk:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
    if args.all_models and args.cases:
        parser.error('use --all-models or a list of cases')
    options = dict(gpu=args.gpu, solver=args.solver, level=args.level, basis=args.basis,
                   semiclassical=args.semiclassical)
    records = all_models(**options) if args.all_models else (
        check(case, **options) for case in args.cases or CASES)
    for row in records:
        print(json.dumps(row, allow_nan=False), flush=True)
