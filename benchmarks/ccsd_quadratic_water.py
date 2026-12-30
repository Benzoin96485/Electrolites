"""Water comparison with Beaujean and Champagne, JCP 145, 044311 (2016)."""
import argparse
import json
import time

import numpy as np
from pyscf import dft, gto, scf
from scipy.optimize import minimize

from benchmarks.ccsd_quadratic import model
from electrolites import cc_polarizability as lr
from electrolites.ccsd_quadratic import hyperpolarizability


def atoms(y, z):
    return [('O', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))]


def geometry(cart=False, level=4):
    """Reoptimize the two independent C2v coordinates, in bohr."""
    def evaluate(x):
        mol = gto.M(atom=atoms(*x), basis='6-311g*', cart=cart, verbose=0, unit='bohr')
        mf = dft.RKS(mol, xc='M06')
        mf.grids.level = level
        mf.small_rho_cutoff = 0
        mf.run(conv_tol=1.e-12, conv_tol_grad=2.e-9)
        if not mf.converged:
            raise RuntimeError('unconverged geometry SCF')
        grad = mf.nuc_grad_method()
        grad.grid_response = True
        g = grad.kernel()
        return mf.e_tot, np.array([g[1, 1]-g[2, 1], g[1, 2]+g[2, 2]])

    result = minimize(evaluate, [1.43, 1.10], jac=True, method='BFGS', tol=2.e-7)
    if np.linalg.norm(result.jac) > 2.e-6:
        raise RuntimeError(result.message)
    return result.x, np.linalg.norm(result.jac)


def basis():
    """Second diffuse shells from Basis Set Exchange, d-aug-cc-pVDZ v0."""
    data = {'H': [.00725, .02730], 'O': [.0206, .0171, .0930]}
    return {e: gto.basis.load('aug-cc-pvdz', e)+[[k, [a, 1.]] for k, a in enumerate(exps)]
            for e, exps in data.items()}


def parallel(b):
    # In this orientation the permanent dipole is parallel to positive z.
    return (np.trace(b[2])+np.trace(b[:, 2])+np.trace(b[:, :, 2]))/5


def check(yz, frozen, gpu=False):
    mol = gto.M(atom=atoms(*yz), basis=basis(), verbose=0, unit='bohr')
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    mc = model(mf, frozen=frozen, gpu=gpu)
    lr._lambda(mc)
    # Table II reports 1064 nm (9400 cm^-1 in the article's Sec. II).
    omega = 9400/219474.6313632
    for w, target in ((0., -15.03), (omega, -16.50)):
        now = time.perf_counter()
        ans = hyperpolarizability(mc, (w, w), tol=1.e-8)
        b = parallel(ans['beta'])
        yield dict(nao=mol.nao, frozen=frozen, method=ans['backend'], frequency=w,
                   parallel=b, published=target, delta=b-target,
                   seconds=time.perf_counter()-now, residual=ans['residual'],
                   defect=ans['lambda_error'], component=ans['beta'][2, 2, 2],
                   tensor=ans['beta'].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cart', action='store_true', help='use 6d for the geometry optimization')
    parser.add_argument('--level', type=int, default=4)
    parser.add_argument('--yz', type=float, nargs=2, help='skip optimization, supply Y and Z in bohr')
    parser.add_argument('--geometry-only', action='store_true')
    parser.add_argument('--static-only', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--frozen', type=int, nargs='+', default=[1, 0])
    args = parser.parse_args()
    yz = args.yz
    if yz is None:
        yz, grad = geometry(args.cart, args.level)
        print(json.dumps(dict(yz=yz.tolist(), gradient=grad, level=args.level, cart=args.cart)),
              flush=True)
    if not args.geometry_only:
        for frozen in args.frozen:
            for row in check(yz, frozen, args.gpu):
                print(json.dumps(row), flush=True)
                if args.static_only:
                    break


if __name__ == '__main__':
    main()
