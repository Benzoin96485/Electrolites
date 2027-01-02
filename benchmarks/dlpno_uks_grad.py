"""Scalar ECP and RI-J controls for the local UKS MP2 energy gradient."""
import argparse

import numpy as np
from pyscf import dft, gto

from benchmarks import dlpno_ump2_second as f
from benchmarks import mp2_ecp_nuclear as ecp
from benchmarks.dlpno_ump2_nuclear import DISPLACEMENT
from electrolites.dlpno_ump2 import DLPNO_UMP2, tighten

CASES = [('nh2', 'pbe0', 'J'), ('nh2', 'tpssh', 'J'), ('nh2', 'cam-b3lyp', 'J'),
         ('mgh', 'lda,vwn', None), ('mgh', 'tpssh', 'J'), ('teh2+', 'pbe0', 'JK'),
         ('teh2+', 'pbe0', 'J'), ('teh2+', 'cam-b3lyp', None)]


def solve(mol, xc, fit, dm=None):
    mf = dft.UKS(mol, xc=xc)
    if fit:
        mf = mf.density_fit(auxbasis=ecp.AUX, only_dfj=fit == 'J')
    mf.grids.level = 0
    mf.small_rho_cutoff = 0.
    mf.direct_scf_tol = 1.e-15
    mf.set(conv_tol=1.e-11, max_cycle=200).kernel(dm)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    return tighten(mf, tol=1.e-12)


def evaluate(name, xc, fit, step=.001, gpu=False):
    mol = (gto.M(atom=f.RADICAL, basis='6-31g', spin=1, verbose=0)
           if name == 'nh2' else ecp.molecule(name))
    mf = solve(mol, xc, fit)
    mp = DLPNO_UMP2(mf, auxbasis=ecp.AUX, frozen_core=name == 'nh2', backend='gpu' if gpu else 'cpu',
                    T_CUT_PNO=1.e-5, c_os=1.2, c_ss=1/3, **f.TIGHT)
    mp.kernel()
    d = DISPLACEMENT[:mol.natm]
    g = mp.nuc_grad_method().kernel()
    sub = mp.nuc_grad_method().kernel([mol.natm-1, 0])
    dm = mf.make_rdm1()

    def at(t):
        moved = mol.set_geom_(mol.atom_coords()+t*d, unit='bohr', inplace=False)
        return mp.copy_for(solve(moved, xc, fit, dm)).kernel()

    p, m, q, r = [at(t*step) for t in (1, -1, 2, -2)]
    slope = (8*(p-m)-q+r)/(12*step)
    errors = dict(total=abs((g*d).sum()-slope), translation=abs(g.sum(axis=0)).max(),
                  subset=abs(g[[-1, 0]]-sub).max())
    if mol.has_ecp():
        core, second, predicted = ecp.integral_probe(mf, mp, d, step)
        errors.update(core=core, second=second, unexplained=abs(slope-(g*d).sum()-predicted))
    print(name, xc, fit, step, gpu, 'analytic', (g*d).sum(), 'slope', slope,
          {k: float(v) for k, v in errors.items()}, flush=True)
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for x in CASES:
        evaluate(*x, gpu=args.gpu)
