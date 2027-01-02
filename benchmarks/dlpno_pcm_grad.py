"""Analytic derivatives of solvated DLPNO-CCSD(T) against finite differences and
canonical CCSD (docs/M5_DLPNO_PCM_GRAD.md).

    python -m benchmarks.dlpno_pcm_grad fd --molecule dimer --pno normal --out fd.json
    python -m benchmarks.dlpno_pcm_grad canonical --molecule peroxide --out limit.json

fd: derivative along one random displacement of all nuclei, and the dipole along one
random field, both with two steps. 'same' tells whether every displaced point has the
pairs, domains, PAO columns and PNO and TNO ranks of the reference.
canonical: difference to the density, dipole and gradient of cc_pcm.
"""
import argparse
import json
import time

import numpy as np
from pyscf import gto, scf
from pyscf.solvent import pcm

from electrolites import cc_pcm, dlpno_pcm, dlpno_pcm_grad

MOLECULES = dict(
    water='O 0 0 .1173; H 0 .7572 -.4692; H .1 -.7572 -.4692',
    peroxide='O 0 .71 -.05; O .03 -.72 -.05; H .79 .89 .42; H -.8 -.91 .4',
    dimer='O -1.55 -.11 .02; H -1.93 .76 .05; H -.6 .04 0; O 1.35 .11 .01; '
          'H 1.68 -.38 .77; H 1.7 -.36 -.74')
TIGHT = dict(E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=200, T_CUT_ITER=0.,
             LOCAL_CONVERGENCE=1e-14)
# every truncation off
FULL = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0.,
            T_CUT_DO_IJ=-1., T_CUT_DO_UV=-1., T_CUT_PRE=0., T_CUT_PAIRS_MP2=0., F_CUT=0.,
            MIN_PNOS=10000)


def reference(name, basis, x=None, field=None, dm=None, eps=78.3553):
    mol = gto.M(atom=MOLECULES[name], basis=basis, verbose=0)
    if x is not None:
        mol = mol.set_geom_(x, unit='Bohr', inplace=False)
    solvent = pcm.PCM(mol)
    solvent.eps, solvent.lebedev_order = eps, 17
    mf = scf.hf.RHF(mol).PCM(solvent)
    if field is not None:
        h = scf.hf.get_hcore(mol)+np.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *args: h
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-9, 200
    mf.kernel(dm)
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf


def selection(s):
    """Discrete choices of a solver, independent of the order of the local orbitals."""
    pairs = sorted((int(k), x.shape[1], tuple(map(int, pao)),
                    tuple(np.flatnonzero(np.any(x != 0, axis=1)).tolist()))
                   for k, pao, x in zip(s.strong, s.pao, s.X))
    return pairs, sorted(x.shape[1] for x in s.X_tno) if s.triples else []


def finite_differences(args, opts):
    mf = reference(args.molecule, args.basis)
    x0, z = mf.mol.atom_coords(), mf.mol.atom_charges()
    r = dlpno_pcm.kernel(mf, args.scheme, triples=args.triples, **opts)
    start = time.time()
    p = dlpno_pcm_grad.kernel(r, gradient=True)
    seconds = time.time()-start
    rng = np.random.default_rng(3)
    step, axis = rng.normal(size=x0.shape), rng.normal(size=3)
    step, axis = step/np.linalg.norm(step), axis/np.linalg.norm(axis)
    kept, dm, rows = selection(r.solver), mf.make_rdm1(), []

    def energy(x, field=None):
        q = dlpno_pcm.kernel(reference(args.molecule, args.basis, x, field, dm), args.scheme,
                             triples=args.triples, **opts)
        return q.e_tot, selection(q.solver) == kept

    for h in args.steps:
        (a, sa), (b, sb) = energy(x0+h*step), energy(x0-h*step)
        (c, sc), (d, sd) = energy(x0, h*axis), energy(x0, -h*axis)
        rows.append(dict(h=h, gradient=(a-b)/2/h-float(np.sum(step*p.gradient)), same=sa and sb,
                         dipole=-(c-d)/2/h+float(axis @ (z @ x0-p.dipole)), same_field=sc and sd))
    torque = np.cross(x0, p.gradient).sum(axis=0)
    hf = np.cross(x0, mf.nuc_grad_method().kernel()).sum(axis=0)
    ranks = [x.shape[1] for x in r.solver.X]
    return dict(rows=rows, gradient=p.gradient.tolist(), dipole=p.dipole.tolist(),
                force_sum=float(abs(p.gradient.sum(axis=0)).max()),
                torque=float(abs(torque).max()), torque_scf=float(abs(hf).max()),
                pno=[min(ranks), float(np.mean(ranks))], pairs=len(ranks),
                strong=int(np.sum(r.solver.strong)), nao=mf.mol.nao, seconds=seconds)


def canonical(args, opts):
    mf = reference(args.molecule, args.basis)
    ref = cc_pcm.kernel(mf, args.scheme, frozen=int(sum(mf.mol.atom_charges() > 2)),
                        gradient=True, tol=1e-10)
    dm = ref.dm.sum(axis=0)
    out = {}
    for name in ('loose', 'normal', 'tight', 'very_tight', 'full'):
        keys = {**opts, **(FULL if name == 'full' else {}), 'pno': 'normal' if name == 'full' else name}
        p = dlpno_pcm_grad.kernel(dlpno_pcm.kernel(mf, args.scheme, **keys), gradient=True)
        out[name] = dict(energy=p.e_tot-ref.e_tot, gradient=float(abs(p.gradient-ref.gradient).max()),
                         dipole=float(abs(p.dipole-ref.dipole).max()), dm=float(abs(p.dm-dm).max()))
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    a.add_argument('mode', choices=['fd', 'canonical'])
    a.add_argument('--molecule', choices=list(MOLECULES), default='water')
    a.add_argument('--basis', default='6-31g')
    a.add_argument('--auxbasis', default='cc-pvdz-ri')
    a.add_argument('--scheme', default='pte')
    a.add_argument('--pno', default='normal')
    a.add_argument('--triples')
    a.add_argument('--steps', type=float, nargs='+', default=[1e-3, 5e-4])
    a.add_argument('--out', required=True)
    args = a.parse_args()
    opts = dict(TIGHT, auxbasis=args.auxbasis)
    if args.mode == 'fd':
        opts['pno'] = args.pno
    result = (finite_differences if args.mode == 'fd' else canonical)(args, opts)
    with open(args.out, 'w') as f:
        json.dump(dict(vars(args), result=result), f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != 'gradient'}, indent=1))


if __name__ == '__main__':
    main()
