"""Trace a discontinuity of the wPBEh reduced-gradient scaling in Libxc."""
import json

import numpy as np
from pyscf import dft, gto
from scipy.spatial import cKDTree

from .tda_cpcm import ATOMS, overlap
from .tda_hessian import flat
from .triplet_grad import solve
from electrolites import tda_hessian


def local(xc, distance):
    """Energy per volume at reduced gradients just below and above unity."""
    rho = .1
    grad = 2*(3*np.pi**2)**(1/3)*rho**(4/3)
    fields = np.array([[rho, rho], [grad*(1-distance), grad*(1+distance)], [0, 0], [0, 0]])
    e = dft.numint.NumInt().eval_xc_eff(xc, fields, deriv=1, xctype='GGA', spin=0)[0]
    return dict(xc=xc, distance=distance, jump=float((e[1]-e[0])*rho))


def match(mf, tree=None):
    """Match retained grid points by atom index and atom-relative position."""
    g, mol = mf.grids, mf.mol
    take = np.flatnonzero(g.atm_idx >= 0)
    centers = g.atm_idx[take]
    keys = np.column_stack([g.coords[take]-mol.atom_coords()[centers], centers])
    if tree is None:
        tree = cKDTree(keys)
    dist, ix = tree.query(keys)
    if dist.max() > 1.e-10 or len(np.unique(ix)) != tree.n or len(ix) != tree.n:
        raise ValueError('SCF quadrature changed')
    return tree, take[np.argsort(ix)]


def grid(td, tree=None):
    mf, mol = td._scf, td.mol
    g = mf.grids
    tree, idx = match(mf, tree)
    ao = dft.numint.eval_ao(mol, g.coords[idx], deriv=1)
    rho = dft.numint.eval_rho(mol, ao, mf.make_rdm1(), xctype='GGA', hermi=1)
    grad = np.linalg.norm(rho[1:], axis=0)
    kf = (3*np.pi**2*rho[0])**(1/3)
    s = np.divide(grad, 2*kf*rho[0], out=np.zeros_like(grad), where=rho[0] > 1.e-14)
    e = mf._numint.eval_xc_eff(mf.xc, rho, deriv=1, xctype='GGA', spin=0)[0]
    return tree, s, e*rho[0]*g.weights[idx]


def displaced(xc, steps=(.001, .0005, .000125)):
    """Compare the molecular residual with the crossing point's XC term."""
    mol = gto.M(atom=ATOMS['water'], basis='sto-3g', verbose=0)
    d = np.random.default_rng(174).normal(size=(3, 3))
    d /= np.linalg.norm(d)

    def build(delta):
        moved = mol.set_geom_(mol.atom_coords()+delta*d, unit='Bohr', inplace=False)
        return solve(moved, xc, True, level=0, dense=True, polish=True, singlet=True)

    td = build(0.)
    tree, s0, e0 = grid(td)
    result = tda_hessian.analyze(td)
    curvature = d.ravel() @ flat(result['hessian']) @ d.ravel()
    for step in steps:
        s, e, energies = [s0], [e0], []
        for sign in (1., -1.):
            other = build(sign*step)
            overlap(td, other, 1)
            _, sx, ex = grid(other, tree)
            s.append(sx)
            e.append(ex)
            energies.append(other._scf.e_tot+other.e[0]-result['energy'])
        crossing = np.flatnonzero(np.any((np.array(s) < 1.) != (s0 < 1.), axis=0))
        yield dict(xc=xc, step=step, energy_residual=sum(energies)-curvature*step**2,
                   reduced_gradients=np.array(s)[:, crossing].T.tolist(),
                   xc_numerator=(e[1]+e[2]-2*e[0])[crossing].tolist())


if __name__ == '__main__':
    for functional in ('HSE06', 'LC_WPBE', 'CAM-B3LYP'):
        for delta in (1.e-5, 1.e-8, 1.e-10):
            print(json.dumps(local(functional, delta), allow_nan=False))
        for row in displaced(functional):
            print(json.dumps(row, allow_nan=False))
