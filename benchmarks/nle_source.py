"""Fresh energy, force, dipole and rotational controls for the mixed NLE source.

Run python -m benchmarks.nle_source [--cavity DROP] [--point] [--gpu].
"""
import argparse
import json

from pyscf import dft, gto, scf

from benchmarks.isodensity_hessian import RADICAL, WATER, check, stretch
from electrolites import moist, nle_hessian, pressure


def build(mol, *, cavity='DROP', point=False, order=11, scheme=None, gpu=False, fit=False,
          xc=None, eps=78.355, high=1.776356, length=37.794523, tolerance=1.e-9, mix=False,
          grid=(30, 110)):
    mf = dft.KS(mol, xc=xc) if xc else scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if xc:
        mf.grids.atom_grid, mf.grids.prune = grid, None
        mf.small_rho_cutoff = 0.
    if fit:
        mf = mf.density_fit()
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf = False
    mf = moist.attach(mf, 'NLE', eps, eps_inf=high, correlation_length=length,
                      nle_source='mixed', point_potential=point, cavity=cavity, scheme=scheme,
                      lebedev_order=order, nonelectrostatic='water' if mix else None)
    if mix:
        mf = pressure.attach(mf, gostshyp=10., pv=2.)
    mf.run(conv_tol=1.e-13, conv_tol_grad=tolerance, max_cycle=350)
    if not mf.converged:
        raise RuntimeError('NLE SCF failed to converge')
    return mf


def probe(mol, options, **kwargs):
    return check(mol, options, build=build, driver=nle_hessian, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('gpu', 'point', 'mix', 'fit', 'radical', 'stencil', 'stretch',
                   'no-angular', 'allow-switch'):
        parser.add_argument('--'+option, action='store_true')
    parser.add_argument('--cavity', choices=['DROP', 'ISWIG', 'SWIG', 'ISODENSITY'], default='DROP')
    parser.add_argument('--scheme', choices=['DROP', 'ORCA7', 'MOIST2'])
    parser.add_argument('--xc')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--high', type=float, default=1.776356)
    parser.add_argument('--eps', type=float, default=78.355)
    parser.add_argument('--length', type=float, default=37.794523, help='correlation length in bohr')
    parser.add_argument('--order', type=int, default=11)
    parser.add_argument('--steps', nargs='+', type=float, default=[.004, .002])
    parser.add_argument('--tolerance', type=float, default=1.e-9)
    args = parser.parse_args()
    options = {k: v for k, v in vars(args).items() if k not in (
        'basis', 'radical', 'stencil', 'stretch', 'no_angular', 'allow_switch', 'steps')}
    if args.stretch:
        if args.mix or args.radical or args.stencil:
            parser.error('HF stretch is a separate closed-shell check without CDS or a full stencil')
        result = stretch(options, args.basis, build=build, driver=nle_hessian,
                         strict=not args.allow_switch)
    else:
        mol = gto.M(atom=RADICAL if args.radical else WATER, basis=args.basis,
                    spin=int(args.radical), verbose=0)
        result = probe(mol, options, steps=args.steps, stencil=args.stencil,
                       angular=not args.no_angular, strict=not args.allow_switch)
    print(json.dumps(dict(options=vars(args), **result)))


if __name__ == '__main__':
    main()
