"""Reoptimize the reference, build the independent CI-ct potential and solve at every point."""
import argparse

import numpy as np

from benchmarks.ct_mcpdft_df import CASES, MODELS, check_match, finite_difference, mesh, reference
from electrolites import ct_mcpdft
from electrolites.ct_mcpdft_grad import ci_response


def scan(case, options, state, *, level=1, atom=1, axis=2, step=.002, field_step=.0001,
         device='cpu', all_coords=False):
    """Test an isolated root with Cauchy derivatives and the PySCF FCI solver."""
    mc = reference(**case)
    mol = mc.mol
    grids = mesh(mol, level, build=True)
    r = ci_response(mc, grids=grids, density_fit=getattr(mc, 'with_df', None),
                    device=device, state=state, **options)
    nroots = max(state+1, case.get('nroots', 1))
    e, ci = ct_mcpdft.ci_energies(mc, grids=grids, nroots=nroots, **options)
    overlap = abs(np.vdot(r.ci_vector, ci[state]))
    if overlap < .99999:
        raise ValueError('unequal target eigenstates')
    op = mol.intor_symmetric('int1e_r', comp=3)[axis]
    nuc = mol.atom_charges() @ mol.atom_coords()[:, axis]
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    checks = []

    def energy(params):
        trial = reference(**params, previous=mc)
        values, c = ct_mcpdft.ci_energies(
            trial, grids=mesh(trial.mol, level), nroots=nroots, **options)
        checks.append(check_match(mc, trial, ci, c, state))
        return values[state]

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
    return r, grad, r.e_tot-e[state], np.array(grad_errors), mu_error, min(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, default='sa')
    parser.add_argument('--model', choices=['lda', 'pbe', 'pbe0', 'sf'], default='pbe')
    parser.add_argument('--state', type=int, default=1)
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--auxbasis')
    parser.add_argument('--cutoff', type=float)
    parser.add_argument('--all', action='store_true', help='displace all nuclear coordinates')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.cutoff and not args.auxbasis:
        parser.error('--cutoff requires --auxbasis')
    case = dict(CASES[args.case], auxbasis=args.auxbasis, metric_cutoff=args.cutoff)
    r, grad, energy, errors, field, overlap = scan(
        case, MODELS[args.model], args.state, level=args.level,
        device='gpu' if args.gpu else 'cpu', all_coords=args.all)
    print('energy, diagnostics', r.e_tot, r.diagnostics)
    print('energy difference', energy)
    print('gradient', grad)
    print('max absolute errors, .002, .001 bohr and Richardson', abs(errors).max(axis=0))
    print('dipole z, errors at .0001, .00005 au and Richardson', r.dipole()[2], field)
    print('smallest target overlap', overlap)


if __name__ == '__main__':
    main()
