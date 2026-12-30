"""Reoptimize density-fitted ct-MC-PDFT states at every geometry or field."""
import argparse

import numpy as np
from pyscf import fci, gto

from benchmarks.ct_mcpdft_gradient import CASES, MODELS, mesh
from benchmarks.dcdcas_gradient import finite_difference, reference
from electrolites import ct_mcpdft
from electrolites.ct_mcpdft_grad import response


def overlaps(center, other, ci0, ci):
    """Absolute CI overlaps with core occupations in two orbital frames."""
    nc = center.ncore
    m = nc + center.ncas
    s = gto.intor_cross('int1e_ovlp', center.mol, other.mol)
    occ = center.mo_coeff[:, :m].T @ s @ other.mo_coeff[:, :m]
    core, active = occ[:nc, :nc], occ[nc:, nc:]
    # Eliminate the fully occupied rows and columns of every Slater minor.
    if nc:
        active -= occ[nc:, :nc] @ np.linalg.solve(core, occ[:nc, nc:])
    return np.abs([np.linalg.det(core)**2 *
                   fci.addons.overlap(ci0, ket, center.ncas, center.nelecas, s=active)
                   for ket in ci])


def roots(mc):
    return mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]


def check_match(center, other, ci0, ci, state):
    if getattr(center, 'with_df', None) and center.with_df.get_naoaux() != other.with_df.get_naoaux():
        raise ValueError('the retained auxiliary rank changed')
    ov = overlaps(center, other, ci0[state], ci)
    if not (ov[state] > .95 and state == np.argmax(ov)):
        raise ValueError(f'check the displaced root and orbital branch, overlaps {ov}')
    return float(ov[state])


def scan(case, options, *, level=1, atom=1, axis=2, step=.002, field_step=.0001,
         device='cpu', all_coords=False):
    """Energy, gradient and dipole tests against the native PySCF integral path."""
    mc = reference(**case)
    grids = mesh(mc.mol, level, build=True)
    state = options.get('state', 0)
    explicit = dict(density_fit=mc.with_df, device=device)
    r = response(mc, grids=grids, **explicit, **options)
    independent = ct_mcpdft.energy(mc, grids=grids, **options)
    primal = ct_mcpdft.energy(mc, grids=grids, **explicit, **options)
    errors = {key: primal[key] - independent[key] for key in primal}
    errors['response'] = r.e_tot - independent['e_tot']
    mol = mc.mol
    op = mol.intor_symmetric('int1e_r', comp=3)[axis]
    nuc = mol.atom_charges() @ mol.atom_coords()[:, axis]
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    checks = []

    def energy(params):
        trial = reference(**params, previous=mc)
        checks.append(check_match(mc, trial, roots(mc), roots(trial), state))
        return ct_mcpdft.energy(trial, grids=mesh(trial.mol, level), **options)['e_tot']

    grad = r.gradient()
    axes = np.ndindex(grad.shape) if all_coords else [(atom, axis)]
    grad_errors = []
    for i, j in axes:
        def displaced(h):
            coords = mol.atom_coords()
            coords[i, j] += h
            return energy(dict(case, atom=list(zip(symbols, coords))))

        grad_errors.append(finite_difference(displaced, step) - grad[i, j])

    def field(t):
        return energy(dict(case, field=-t*op)) + nuc*t

    mu_error = finite_difference(field, field_step) - r.dipole()[axis]
    return r, grad, errors, np.array(grad_errors), mu_error, min(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, default='sa')
    parser.add_argument('--model', choices=MODELS, default='pbe')
    parser.add_argument('--state', type=int, default=0)
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--auxbasis', default='weigend')
    parser.add_argument('--cutoff', type=float)
    parser.add_argument('--all', action='store_true', help='displace all nuclear coordinates')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    case = dict(CASES[args.case], auxbasis=args.auxbasis, metric_cutoff=args.cutoff)
    options = dict(MODELS[args.model], state=args.state)
    r, grad, energies, errors, field, overlap = scan(
        case, options, level=args.level, device='gpu' if args.gpu else 'cpu', all_coords=args.all)
    print('energy, diagnostics', r.e_tot, r.diagnostics)
    print('component differences', energies)
    print('gradient', grad)
    print('DF contributions', r.df_terms([1]))
    print('max absolute errors, .002, .001 bohr and Richardson', abs(errors).max(axis=0))
    print('dipole z, errors at .0001, .00005 au and Richardson', r.dipole()[2], field)
    print('smallest target overlap', overlap)


if __name__ == '__main__':
    main()
