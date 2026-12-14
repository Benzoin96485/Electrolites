"""Check a high-spin DLPNO gradient with fresh, displaced energy solves.

Run as a module from the repository root. Coordinates in the JSON are
zero-based. Step sizes use bohr and gradients use Hartree/bohr.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.dlpno.setup import orthogonalization_trace


GEOMETRY = 'C 0 0 0; H .14 .97 .36; H -.09 -.85 .63'
TIGHT = dict(E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-11, MAXITER=200,
             T_CUT_ITER=0., LOCAL_CONVERGENCE=1e-12)
CUTS = dict(T_CUT_PNO=2e-4, T_CUT_PNO_MP2=2e-5, T_CUT_TRACE=0.,
            T_CUT_TRACE_MP2=0., T_CUT_ENERGY=0., T_CUT_ENERGY_MP2=0.,
            MIN_PNOS=1, MIN_TNOS=1, T_CUT_TNO=1e-5, T_CUT_TNO_PRE=1e-4)


class ObservedEnergy(CPUUDLPNO):
    """Record selections without changing the energy equations."""

    def set_pairs(self, mask, dom):
        super().set_pairs(mask, dom)
        self.selections.setdefault('pair_domains', []).append(dict(
            pairs=self.pl.pairs, pao=self.pao, ri=self.ribfs))

    def lmp2_pnos(self):
        super().lmp2_pnos()
        self.selections['mp2_ranks'] = [x.shape[1] for x in self.Xpno]

    def tno_transform(self, t_cut):
        super().tno_transform(t_cut)
        self.selections.setdefault('triples', []).append(dict(
            triplets=self.trip, scales=self.tno_scale, pao=self.t_paos,
            ri=self.t_ribfs, ranks=[self.Xpno[q].shape[1] for q in self.tp]))


def native(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def energy(args, displacement=None):
    mol = gto.M(atom=GEOMETRY, spin=args.spin, charge=2-args.spin,
                basis=args.basis, verbose=0)
    if displacement:
        xyz = mol.atom_coords()
        i, j, h = displacement
        xyz[i, j] += h
        mol.set_geom_(xyz, unit='Bohr')
    mf = (scf.ROHF if args.reference == 'rohf' else scf.UHF)(mol)
    if args.df:
        mf = mf.density_fit()
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'SCF did not converge at {displacement}')
    d = ObservedEnergy(mf, reference=args.reference, verbose=0, **TIGHT,
                       triples=args.level if args.level.startswith('t') else None,
                       **(CUTS if args.truncated else {}))
    if args.level == 'mp2':
        d.stop_after = 'mp2'
    d.selections = {}
    pivots = []
    token = orthogonalization_trace.set(pivots)
    try:
        d.kernel()
    finally:
        orthogonalization_trace.reset(token)
    nvirt = mol.nao-mol.nelec[0]
    # A different basis for the complete alpha virtual space spans the
    # same subspace. Keep the individual pivots for incomplete domains.
    d.selections.update(
        pivots=[(n, None if rank == nvirt else cols, rank) for n, cols, rank in pivots],
        strong=d.strong, pair_ranks=[x.shape[1] for x in d.Xpno[:len(d.pl)]],
        uv=d.doi_uv > d.opt['T_CUT_DO_UV'],
        f_masks=[abs(f) > d.opt[cut] for f in (d.Fa_lmo, d.Fb_lmo)
                 for cut in ('F_CUT', 'F_CUT_T')])
    d.selections = json.loads(json.dumps(d.selections, default=native))
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', choices=('rohf', 'qro'), default='rohf')
    p.add_argument('--spin', type=int, choices=(1, 2), default=1)
    p.add_argument('--basis', default='sto-3g')
    p.add_argument('--df', action='store_true')
    p.add_argument('--truncated', action='store_true')
    p.add_argument('--level', choices=('mp2', 'ccsd', 't0', 't1'), default='t1')
    p.add_argument('--full', action='store_true', help='check every Cartesian coordinate')
    p.add_argument('--step', type=float, default=1e-4)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    h = args.step
    if not np.isfinite(h) or h <= 0:
        p.error('--step must be positive and finite')
    center = energy(args)
    method = center.nuc_grad_method()
    g = method.kernel()
    rows = []
    for i, j in (np.ndindex(g.shape) if args.full else [(1, 2), (0, 1)]):
        plus, minus = (energy(args, (i, j, s*h)) for s in (1, -1))
        changed = [key for key, value in center.selections.items()
                   if plus.selections[key] != value or minus.selections[key] != value]
        fd = (plus.e['tot']-minus.e['tot'])/(2*h)
        rows.append(dict(coord=[i, j], plus=plus.e, minus=minus.e, fd=fd,
                         error=g[i, j]-fd, changed=changed))
    error = float(np.max([abs(r['error']) for r in rows]))
    report = dict(options=vars(args), geometry_angstrom=GEOMETRY, thresholds=center.opt,
                  center=center.e, selections=center.selections, gradient=g,
                  response=method.diagnostics, points=rows, max_error=error,
                  translation=g.sum(axis=0))
    Path(args.output).write_text(json.dumps(report, default=native, indent=2)+'\n')
    print(f'{len(rows)} components, max absolute error {error:.3e} Eh/bohr')
    if any(r['changed'] for r in rows):
        raise SystemExit('Discrete selections changed. Inspect the report before comparing gradients.')
    if not np.isfinite(error) or error > 2e-8:
        raise SystemExit('Gradient check failed')


if __name__ == '__main__':
    main()
