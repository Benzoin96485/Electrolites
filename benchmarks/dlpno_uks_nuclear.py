"""UKS local MP2 curvature. Track spin-specific wPBEh branch crossings."""
import argparse

import numpy as np
from pyscf import dft

from benchmarks import dlpno_ump2_nuclear as b
from benchmarks.tda_hessian_xc_switch import match
from electrolites.dlpno_ump2 import tighten

CASES = [('lda,vwn', None), ('pbe', None), ('pbe0', 'J'), ('tpssh', 'JK'),
         ('cam-b3lyp', None), ('cam-b3lyp', 'JK'), ('r2scan', None)]


def sample(mf, tree=None):
    tree, idx = match(mf, tree)
    ao = dft.numint.eval_ao(mf.mol, mf.grids.coords[idx], deriv=1)
    rho = np.array([dft.numint.eval_rho(mf.mol, ao, d, xctype='GGA', hermi=1)
                    for d in mf.make_rdm1()])
    n = rho[:, 0]
    scale = 2*np.cbrt(6*np.pi**2*n)*n
    s = np.divide(np.linalg.norm(rho[:, 1:], axis=1), scale, out=np.zeros_like(n), where=n > 1.e-14)
    exc = mf._numint.eval_xc_eff(mf.xc, rho, deriv=1, xctype='GGA', spin=1)[0]
    return tree, s, exc*n.sum(axis=0)*mf.grids.weights[idx]


def trace():
    """Compare the four-point energy residual with the crossing XC terms."""
    mp = b.field.solve(xc='hse06', grid=0, scaled=True)
    v = b.DISPLACEMENT
    tree, s0, e0 = sample(mp.mf)
    z = b.dlpno_field.nuclear_hessian(mp, [v])
    hess = z.components['reference'][0, 0]
    for h in (.001, .0003, .0001):
        s, ex, energies = [], [], []
        for t in (1, -1, 2, -2):
            mol = mp.mol.set_geom_(mp.mol.atom_coords()+v*h*t, unit='bohr', inplace=False)
            mf = dft.UKS(mol, xc='hse06')
            mf.grids.level = 0
            mf.small_rho_cutoff = 0.
            mf.direct_scf_tol = 1.e-15
            mf.set(conv_tol=1.e-11, max_cycle=200).kernel(mp.mf.make_rdm1())
            tighten(mf, tol=1.e-12)
            _, si, ei = sample(mf, tree)
            s.append(si)
            ex.append(ei-e0)
            energies.append(mf.e_tot-mp.mf.e_tot)
        changed = np.any((np.array(s) < 1.) != (s0 < 1.), axis=0)
        w = np.array([16, 16, -1, -1])/12
        print('h', h, 'spin crossings', changed.sum(axis=1), 's0', s0[changed],
              'XC numerator', w @ np.array(ex)[:, changed.any(axis=0)].sum(axis=1),
              'SCF residual', w @ energies-hess*h*h, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='numpy', choices=('numpy', 'cupy'))
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()
    if args.trace:
        trace()
    else:
        for xc, fit in CASES:
            b.direction(xc=xc, fit=fit, backend=args.backend, scaled=True, grid=0)
        for fit in (None, 'JK'):
            for step in (.001, .0001):
                b.direction(xc='hse06', fit=fit, backend=args.backend, scaled=True, grid=0, step=step)
