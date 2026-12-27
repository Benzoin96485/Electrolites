"""Compare strong-pair screening for Cartesian derivatives.

The built-in water example places a weak pair near a cutoff for testing.
User-supplied XYZ files use the normal pair cutoff. Steps are in bohr.
"""
import argparse
import json
import time

import numpy as np
from pyscf import gto, scf

from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.selection import evaluate, probe_pairs, promote_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xyz', help='XYZ file in Angstrom, neutral closed-shell molecule')
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--atom', type=int, default=2, help='one-based atom index')
    parser.add_argument('--axis', choices='xyz', default='y')
    parser.add_argument('--step', type=float, default=.0005)
    parser.add_argument('--margin', type=float, default=0., help='fractional pair cutoff buffer')
    parser.add_argument('--hessian', action='store_true',
                        help='screen all axes together and check the full gradient Jacobian')
    args = parser.parse_args()
    mol = gto.M(atom=args.xyz or 'O 0 0 0; H 0 .76 .59; H .07 -.75 .57',
                basis=args.basis, verbose=0)
    if not 1 <= args.atom <= mol.natm or args.step <= 0. or not 0. <= args.margin < 1.:
        parser.error('invalid atom, step or margin')
    index = args.atom - 1, 'xyz'.index(args.axis)
    options = {} if args.xyz else dict(T_CUT_PAIRS=.0065375)
    h = args.step

    def driver(delta, axis=index):
        x = mol.atom_coords()
        x[axis] += delta
        geom = mol.set_geom_(x, unit='Bohr', inplace=False)
        mf = scf.RHF(geom).density_fit().run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
        if not mf.converged:
            raise RuntimeError('Unconverged reference')
        return LocalDLPNO(mf, triples='t1', E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-10,
                          MAXITER=150, lmo_cut=1.e-6, pao_cut=1.e-6, **options)

    def stencil(label, center, refresh=False):
        left, right = (evaluate(driver(d), center.selection, refresh=refresh) for d in (-h, h))
        fd = (right.energy - left.energy) / (2*h)
        curvature = ((left.energy - center.energy) + (right.energy - center.energy)) / h**2
        g = float(center.gradient[index])
        print(json.dumps(dict(branch=label, center_Eh=center.energy, gradient=g, fd=fd,
                              residual=fd-g, curvature=curvature)), flush=True)

        if args.hessian:
            columns = []
            start = time.monotonic()
            for axis in axes:
                minus, plus = (evaluate(driver(d, axis), center.selection, gradient=True,
                                        refresh=refresh) for d in (-h, h))
                columns.append(((plus.gradient - minus.gradient) / (2*h)).ravel())
            matrix = np.column_stack(columns)
            defect = matrix - matrix.T
            print(json.dumps(dict(branch=label, gradient_calls=2*len(axes),
                                  max_antisymmetry=float(np.max(abs(defect))),
                                  frobenius_defect=float(np.linalg.norm(defect)),
                                  seconds=time.monotonic()-start)), flush=True)

    axes = list(np.ndindex(mol.natm, 3)) if args.hessian else [index]
    baseline = evaluate(driver(0.), gradient=True)
    ref = baseline.selection
    start = time.monotonic()
    probes = [probe_pairs(driver(d, axis), ref) for axis in axes for d in (-h, h)]
    mid = time.monotonic()
    common = promote_pairs(driver(0.), ref, *probes, margin=args.margin)
    elapsed = time.monotonic() - mid
    promoted = evaluate(driver(0.), common.selection, gradient=True)
    print(json.dumps(dict(probe_seconds=mid-start, rebuild_seconds=elapsed,
                          requested=[p.promotions() for p in probes],
                          promoted=common.promoted_pairs, margin=args.margin,
                          center_shift_Eh=promoted.energy-baseline.energy,
                          max_gradient_change=float(np.max(abs(promoted.gradient-baseline.gradient))))),
          flush=True)
    stencil('rescreen', baseline, refresh=True)
    stencil('replay', baseline)
    stencil('promoted', promoted)


if __name__ == '__main__':
    main()
