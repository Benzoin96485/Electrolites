"""Compare fresh screening, frozen ranks, common ranks and a T0 window.

The built-in water example deliberately crosses a TNO cutoff. For a
lower-rank center try --offset=-0.0005. All displacements are in bohr.
"""
import argparse
import json
import time

from pyscf import gto, scf

from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.selection import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xyz', help='XYZ file in Angstrom, closed-shell neutral molecule')
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--atom', type=int, default=2, help='one-based index')
    parser.add_argument('--axis', choices='xyz', default='y')
    parser.add_argument('--offset', type=float, default=0.)
    parser.add_argument('--step', type=float, default=.0005)
    parser.add_argument('--width', type=float, nargs='*', default=[.001, .01, .1])
    parser.add_argument('--passes', type=int, default=3)
    args = parser.parse_args()
    mol = gto.M(atom=args.xyz or 'O 0 0 0; H 0 .76 .59; H .07 -.75 .57',
                basis=args.basis, verbose=0)
    if not 1 <= args.atom <= mol.natm or args.step <= 0 or args.passes < 1:
        parser.error('invalid atom, step or pass count')
    index = args.atom-1, 'xyz'.index(args.axis)
    options = {} if args.xyz else dict(MIN_TNOS=1, T_CUT_TNO=5.4028e-6)

    def driver(sign):
        xyz = mol.atom_coords()
        xyz[index] += args.offset + sign*args.step
        geom = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        mf = scf.RHF(geom).density_fit().run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
        if not mf.converged:
            raise RuntimeError('Unconverged reference')
        return LocalDLPNO(mf, triples='t1', E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-10,
                          MAXITER=150, lmo_cut=1.e-6, pao_cut=1.e-6, **options)

    def stencil(name, ref=None, refresh=False, width=0.):
        start = time.monotonic()
        c = evaluate(driver(0), ref, gradient=True, t0_width=width)
        if ref is None:
            ref = c.selection
        l, r = [evaluate(driver(s), ref, refresh=refresh, t0_width=width) for s in (-1, 1)]
        fd = (r.energy-l.energy)/(2*args.step)
        k = ((l.energy-c.energy)+(r.energy-c.energy))/args.step**2
        print(json.dumps(dict(method=name, width=width, seconds=time.monotonic()-start,
                              energy=c.energy, gradient=float(c.gradient[index]), fd=fd,
                              curvature=k, changes=[len(q.changes) for q in (l, c, r)],
                              increases=[len(q.rank_increases) for q in (l, c, r)])), flush=True)
        return c, l, r

    center, left, right = stencil('replay')
    stencil('rescreen', refresh=True)
    ref = center.selection
    probes = (left, right)
    for iteration in range(1, args.passes+1):
        if not any(q.rank_increases for q in probes):
            break
        ref = ref.common_ranks(*probes)
        probes = stencil(f'common-{iteration}', ref)
    if any(q.rank_increases for q in probes):
        raise RuntimeError('Common ranks did not stabilize within the pass limit')
    for width in args.width:
        stencil('T0 interpolation', width=width)


if __name__ == '__main__':
    main()
