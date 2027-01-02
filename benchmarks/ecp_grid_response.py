"""Isolate the effect of the ECP grid radii in a molecular force."""
import argparse

import numpy as np
from pyscf import gto
from pyscf.dft import gen_grid, radi
from pyscf.grad.rks import grids_response_cc
from scipy.spatial import cKDTree

from electrolites._ecp_grid import response_grid
from electrolites._population import host
from electrolites.composite_3c import composite, _CompositeGrad


CASES = {'agh': ('Ag 0 0 0; H .3 .1 1.61', 0),
         'sbh2': ('Sb 0 0 0; H 0 1.24 1.21; H .17 -1.19 1.31', 1),
         'csf': ('Cs 0 0 0; F 0 0 2.4', 0),
         'hi': ('I 0 0 0; H .1 0 1.6', 0)}


def grids_for(mol, level=1, scheme='treutler'):
    grids = gen_grid.Grids(mol)
    grids.level = level
    grids.alignment = 1
    if scheme == 'becke':
        grids.radii_adjust = radi.becke_atomic_radii_adjust
    elif scheme == 'none':
        grids.radii_adjust = None
    return grids.build(sort_grids=False)


def weight_error(grids, calculator):
    """Compare each moving grid's zeroth order to the SCF partition."""
    errors = []
    for i, (xyz, w, _) in enumerate(grids_response_cc(calculator)):
        mask = grids.atm_idx == i
        distance, index = cKDTree(xyz).query(grids.coords[mask])
        if max(distance) > 1.e-11:
            raise ValueError('different atomic grids')
        errors.extend(abs(grids.weights[mask]-w[index]))
    return float(max(errors))


def solve(name, method, level=1, gpu=False):
    atoms, spin = CASES[name]
    mol = gto.M(atom=atoms, spin=spin, basis={'default': [[0, [1., 1.]]]},
                parse_arg=False, verbose=0)
    mf = composite(mol, method, gpu=gpu)
    mf.grids.level = level
    mf.small_rho_cutoff = 0.
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'SCF failed for {name} {method}')
    return mf


def gradient(mf, original=False):
    g = mf.nuc_grad_method()
    g.grid_response = True
    if original:
        # Disable only the response-grid override. Keep the same SCF
        # density, contracted ECP derivative and all 3c contributions.
        g.get_veff = super(_CompositeGrad, g).get_veff
    return host(g.kernel())


def displaced(mf, step=.002):
    mol = mf.mol
    xyz = mol.atom_coords()
    v = np.zeros_like(xyz)
    v[-1, 2] = 1.
    dm = mf.make_rdm1()
    energies = []
    for k in (2, 1, -1, -2):
        trial = mol.set_geom_(xyz+k*step*v, unit='Bohr', inplace=False)
        scan = mf.as_scanner()
        energies.append(float(scan(trial, dm0=dm)))
        if not scan.converged:
            raise RuntimeError(f'displaced SCF failed at {k*step}')
    return float(np.dot(energies, [-1, 8, -8, 1])/(12*step))


def check(name, method, level=1, gpu=False):
    mf = solve(name, method, level)
    grids = mf.grids
    before = weight_error(grids, grids)
    after = weight_error(grids, response_grid(grids))
    raw = gradient(mf, True)
    force = gradient(mf)
    result = dict(before=before, after=after, native=float(raw[-1, 2]), analytic=float(force[-1, 2]))
    for h in (.002, .001):
        result[f'fd{h}'] = displaced(mf, h)
    if gpu:
        device = solve(name, method, level, True)
        result['gpu'] = float(np.max(abs(gradient(device)-force)))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', default='B3LYP-3c')
    p.add_argument('--level', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('names', nargs='*')
    args = p.parse_args()
    for name in args.names or CASES:
        print(name, args.method, check(name, args.method, args.level, args.gpu), flush=True)
