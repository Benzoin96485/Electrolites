"""Independent spatial-orbital 2n+1 control for water static and SHG beta."""
import argparse
from itertools import permutations
import json

import numpy as np
from pyscf import gto, scf, tdscf

from electrolites import multipole
from .ccsd_quadratic_water import atoms, basis, geometry, parallel


def quadratic(mf, w):
    """Contract exclusively first-order RHF solutions at -2w, w and w."""
    c = mf.mo_coeff
    n = c.shape[1]
    k = mf.mol.nelectron//2
    dim = (n-k)*k
    e = mf.mo_energy
    a, b = [x.reshape(dim, dim) for x in tdscf.rhf.get_ab(mf)]
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    pos = c.T@r@c
    rhs = -pos[:, :k, k:].reshape(3, dim).T
    error = []

    def first(z):
        mat = np.block([[a-z*np.eye(dim), b], [b, a+z*np.eye(dim)]])
        x, y = np.linalg.solve(mat, np.vstack([rhs, rhs])).T.reshape(3, 2, k, n-k).swapaxes(0, 1)
        dm = np.zeros_like(pos)
        dm[:, k:, :k] = x.swapaxes(-2, -1)
        dm[:, :k, k:] = y
        j, v = mf.get_jk(dm=c@dm@c.T, hermi=0)
        f = pos+c.T@(2*j-v)@c
        diff = (e[:, None]-e[None, :]-z)*dm
        diff[:, k:, :k] += f[:, k:, :k]
        diff[:, :k, k:] -= f[:, :k, k:]
        error.append(float(np.max(abs(diff))))
        return f, dm

    incident = first(w)
    inputs = (first(-2*w) if w else incident, incident, incident)
    result = np.zeros((3, 3, 3))
    signs = np.where(np.arange(n) < k, -1., 1.)
    for i, j, l_ in permutations(range(3)):
        f, x, y = inputs[i][0], inputs[j][1], inputs[l_][1]
        block = np.einsum('aij,bjk,cki,i->abc', f, x, y, signs, optimize=True)
        result -= 2.*block.transpose(np.argsort([i, j, l_]))
    return result, max(error)


def compare(yz, small=False):
    m = gto.M(atom=atoms(*yz), basis='sto-3g' if small else basis(), verbose=0, unit='bohr')
    mf = scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise ArithmeticError('unconverged RHF orbitals')
    static = multipole.hyperpolarizability(mf, tol=1.e-11)
    for wn in (0., 9400., 1.e7/1064):
        beta, err = quadratic(mf, wn/219474.6313632)
        r = dict(yz=list(yz), energy=mf.e_tot, wn=wn, residual=err, beta=parallel(beta))
        if not wn:
            r['static_error'] = float(np.max(abs(beta-static)))
        yield r


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--level', type=int)
    p.add_argument('--cart', action='store_true')
    p.add_argument('--small', action='store_true')
    args = p.parse_args()
    yz = 1.450286023505892, 1.0876697305037901
    if args.level is not None:
        yz, _ = geometry(args.cart, args.level)
    for row in compare(yz, args.small):
        print(json.dumps(row))
