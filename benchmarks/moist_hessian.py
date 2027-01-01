"""Displaced energy, gradient and dipole controls for fixed-radius MOIST.

Run python -m benchmarks.moist_hessian --model slic [--gpu] [--stretch].
Each displacement starts a fresh SCF with the same solvent settings.
"""
import argparse
import json

from pyscf import dft, gto, scf

from benchmarks.isodensity_hessian import MODELS, PARAMS, RADICAL, WATER, check, stretch
from electrolites import moist, moist_hessian, pressure


def build(mol, *, model='iefpcm', cavity='DROP', point=False, order=11, scheme=None,
          gpu=False, fit=False, xc=None, eps=78.355, tolerance=1.e-9, cfc=None):
    mf = dft.KS(mol, xc=xc) if xc else scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if xc:
        mf.grids.atom_grid, mf.grids.prune = (30, 110), None
        mf.small_rho_cutoff = 0.
    if fit:
        mf = mf.density_fit()
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf = False
    mf = moist.attach(mf, MODELS[model], eps, cavity=cavity, scheme=scheme, lebedev_order=order,
                      point_potential=point, cfc=cfc, **PARAMS.get(model, {}))
    if model == 'mix':
        mf = pressure.attach(mf, gostshyp=10., pv=2.)
    mf.run(conv_tol=1.e-13, conv_tol_grad=tolerance, max_cycle=350)
    if not mf.converged:
        raise RuntimeError('MOIST SCF failed to converge')
    return mf


def probe(mol, options, **kwargs):
    return check(mol, options, build=build, driver=moist_hessian, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('point', 'gpu', 'fit', 'radical', 'stretch', 'stencil', 'allow-switch',
                   'no-angular'):
        parser.add_argument('--'+option, action='store_true')
    parser.add_argument('--model', choices=MODELS, default='iefpcm')
    parser.add_argument('--cavity', choices=['DROP', 'CFC-DROP', 'ISWIG', 'SWIG'], default='DROP')
    parser.add_argument('--cfc', type=float, nargs=3, metavar=('A1', 'A2', 'C'))
    parser.add_argument('--scheme', choices=['DROP', 'ORCA7', 'MOIST2'])
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--xc')
    parser.add_argument('--order', type=int, default=11)
    parser.add_argument('--steps', type=float, nargs='+', default=[.004, .002])
    parser.add_argument('--tolerance', type=float, default=1.e-9)
    args = parser.parse_args()
    options = {k: v for k, v in vars(args).items() if k not in (
        'radical', 'stretch', 'stencil', 'allow_switch', 'no_angular', 'basis', 'steps')}
    if args.stretch:
        if args.radical or args.stencil:
            parser.error('the closed-shell HF stretch uses its own displacements')
        result = stretch(options, args.basis, build=build, driver=moist_hessian,
                         strict=not args.allow_switch)
    else:
        mol = gto.M(atom=RADICAL if args.radical else WATER, spin=int(args.radical),
                    basis=args.basis, verbose=0)
        result = probe(mol, options, steps=args.steps, stencil=args.stencil,
                       strict=not args.allow_switch, angular=not args.no_angular)
    print(json.dumps(dict(options=vars(args), **result)))


if __name__ == '__main__':
    main()
