"""Resolve one MP2 or CC PNO switch on a closed-shell finite-difference stencil.

The built-in H2/6-31G example has a deliberately tuned cutoff at 1.4 bohr.
XYZ files use the normal CCSD(T1) settings. Steps are in bohr.
"""
import argparse

from pyscf import gto, scf

from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.pao_stencil import common_pivots
from electrolites.dlpno.pno_window import interpolate_cc_pno, interpolate_mp2_pno
from electrolites.dlpno.selection import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xyz', help='XYZ file in Angstrom, neutral closed-shell molecule')
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--atom', type=int, default=2, help='one-based atom index')
    parser.add_argument('--axis', choices='xyz', default='z')
    parser.add_argument('--step', type=float, default=5.e-4)
    parser.add_argument('--stage', choices=('cc', 'mp2'), default='cc')
    parser.add_argument('--width', type=float, default=.02)
    parser.add_argument('--gap-width', type=float, help='spread the center energy gap over this width')
    parser.add_argument('--cc-ranks', type=int, nargs=2, metavar=('R0', 'R1'),
                        help='CC ranks to couple to the two MP2 endpoints')
    parser.add_argument('--pair', type=int, nargs=2, metavar=('I', 'J'), help='zero-based pair labels')
    parser.add_argument('--low', type=int, help='lower rank in the selected stage')
    parser.add_argument('--minimum', type=float, default=1.e-10, help='PAO eigenvalue floor')
    parser.add_argument('--pivots-only', action='store_true', help='stop after planning PAO columns')
    args = parser.parse_args()
    if args.stage != 'mp2' and args.cc_ranks:
        parser.error('--cc-ranks requires --stage mp2')
    if not 0. < args.width < 1. or (args.gap_width is not None and
                                   not args.width <= args.gap_width < 1.):
        parser.error('expected 0 < width <= gap-width < 1')
    if args.xyz:
        if not args.pivots_only and (args.pair is None or args.low is None):
            parser.error('supply --pair I J and --low R or use --pivots-only')
        mol = gto.M(atom=args.xyz, basis=args.basis, verbose=0)
        options = dict(triples='t1', frozen_core=True)
    else:
        mol = gto.M(atom='H 0 0 0; H 0 0 1.4', basis=args.basis, unit='Bohr', verbose=0)
        options = dict(triples=None, frozen_core=False, MIN_PNOS=1,
                       T_CUT_PNO_DIAG_SCALE=1., T_CUT_TRACE=0., T_CUT_ENERGY=0.,
                       T_CUT_PNO=.00158537)
        if args.stage == 'mp2':
            options.update(T_CUT_PNO_MP2=.00158537, T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0.)
            if args.cc_ranks is None:
                args.cc_ranks = (1, 2)
    if not 1 <= args.atom <= mol.natm or not 0. < args.step < float('inf'):
        parser.error('invalid atom index or step')
    index = args.atom-1, 'xyz'.index(args.axis)
    step = args.step

    def at(x):
        xyz = mol.atom_coords()
        xyz[index] += x
        geom = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        mf = scf.RHF(geom).density_fit().run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
        if not mf.converged:
            raise RuntimeError('RHF failed to converge')
        return LocalDLPNO(mf, T_CUT_ITER=0., lmo_cut=1.e-6, pao_cut=1.e-6, E_CONVERGENCE=1.e-11,
                          R_CONVERGENCE=1.e-10, MAXITER=150, **options)

    center, left, right = at(0.), at(-step), at(step)
    initial = evaluate(center).selection
    plan = common_pivots(center, initial, left, right, minimum=args.minimum)
    ref = plan.selection
    print(f'PAO domains changed {len(plan.changed)}, worst eigenvalue '
          f'{plan.worst_before:.6g} -> {plan.worst_after:.6g}')
    if args.pivots_only:
        return
    print(f'step {step:.6g} bohr, relative half-width {args.width:.6g}')
    print('method                gradient     energy FD       FD minus gradient')
    for label, refresh in [('rescreened', True), ('fixed', False)]:
        z = evaluate(center, ref, gradient=True, refresh=refresh)
        a, b = (evaluate(d, ref, refresh=refresh) for d in (left, right))
        g = z.gradient[index]
        fd = (b.energy-a.energy)/(2*step)
        print(f'{label:13s} {g:15.9f} {fd:15.9f} {fd-g:15.3g}')
    opts = dict(reference=ref, pair=tuple(args.pair or (0, 0)),
                low=args.low if args.low is not None else 1, width=args.width)
    mix = interpolate_mp2_pno if args.stage == 'mp2' else interpolate_cc_pno
    if args.cc_ranks:
        opts['cc_ranks'] = tuple(args.cc_ranks)

    def compare(label, **settings):
        z = mix(center, gradient=True, **settings)
        a, b = (mix(d, **settings) for d in (left, right))
        g = z.gradient[index]
        fd = (b.energy-a.energy)/(2*step)
        print(f'{label:13s} {g:15.9f} {fd:15.9f} {fd-g:15.3g}')
        return z

    anchor = compare('interpolated', **opts)
    if args.gap_width is not None:
        if anchor.high_energy is None or anchor.low_energy is None:
            parser.error('calibration requires a center inside the narrow window')
        gap = anchor.high_energy-anchor.low_energy
        compare('broad', **dict(opts, width=args.gap_width))
        compare('constant gap', **opts, gap=gap, gap_width=args.gap_width)
        model = anchor.linearize_gap(center.mol)
        compare('linear gap', **opts, gap=model, gap_width=args.gap_width)
        print(f'gap projection RMS {model.residual_rms:.3g} Eh/bohr')
        print(f'center gap {gap:.9g} Eh, gap half-width {args.gap_width:.6g}')
    w = anchor.weight
    print(f'{args.stage} weight {w.value:.9f}, derivative {w.gradient[index]:.9g}')
    if anchor.high_energy is not None and anchor.low_energy is not None:
        term = (anchor.high_energy-anchor.low_energy)*w.gradient[index]
        print(f'original weight contribution {term:.9g} Eh/bohr')


if __name__ == '__main__':
    main()
