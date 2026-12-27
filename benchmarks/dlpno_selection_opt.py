"""Small, reproducible tests of DLPNO screening refresh during geometry optimization.

Run a single case, e.g. python benchmarks/dlpno_selection_opt.py formaldehyde terminal.
This is a diagnostic BFGS trajectory in a fixed internal slice, not a geometry optimizer.
"""
import argparse
import json
import time

import numpy as np
from pyscf import gto, scf

from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.selection import evaluate

CASES = {
    'water': ('cc-pvdz', 'O 0 0 0; H 0 .76 .59; H .07 -.75 .57'),
    'formaldehyde': ('cc-pvdz', 'O .60 0 0; C -.60 0 0; H -1.19 .94 0; H -1.19 -.94 0'),
    'methanol': ('6-31g', 'C 0 0 0; O 1.42 0 0; H 1.74 .90 0; H -.36 -1.03 0; '
                           'H -.36 .51 .89; H -.36 .51 -.89'),
    'eclipsed': ('6-31g', 'C 0 0 0; O 1.42 0 0; H 1.74 .90 0; H -.36 1.03 0; '
                           'H -.36 -.51 .89; H -.36 -.51 -.89'),
}


def reference(mol):
    mf = scf.RHF(mol).density_fit().run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def driver(mf):
    return LocalDLPNO(mf, triples='t1', lmo_cut=1.e-6, pao_cut=1.e-6,
                      E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-10, MAXITER=150,
                      T_CUT_ITER=0., LOCAL_CONVERGENCE=1.e-12)


def initial_frame(mol):
    x = mol.atom_coords()
    rotations = np.cross(np.eye(3), (x-x.mean(axis=0))[:, None, :]).transpose(0, 2, 1)
    external = np.column_stack((np.tile(np.eye(3), (len(x), 1)), rotations.reshape(-1, 3)))
    basis = np.linalg.qr(external, mode='complete')[0][:, 6:]
    h = reference(mol).Hessian().kernel().transpose(0, 2, 1, 3).reshape(x.size, x.size)
    k, v = np.linalg.eigh(basis.T @ h @ basis)
    return basis, (v * np.maximum(k, .01)) @ v.T


def torsion_curvature(mol, x):
    """Local energy curvature along the normalized methyl rotation tangent."""
    center = evaluate(driver(reference(mol.set_geom_(x, unit='Bohr', inplace=False))))
    axis = x[1]-x[0]
    v = np.zeros_like(x)
    v[3:] = np.cross(axis, x[3:]-x[0])
    v /= np.linalg.norm(v)
    for h in (.001, .003):
        offsets = []
        for sign in (-1, 1):
            m = mol.set_geom_(x+sign*h*v, unit='Bohr', inplace=False)
            offsets.append(evaluate(driver(reference(m)), center.selection).energy-center.energy)
        print(json.dumps(dict(h=h, torsion_curvature=sum(offsets)/h**2)), flush=True)


def trajectory(name, mode, tolerance=3.e-7, radius=.025, torsion=False):
    """Compare full, terminal, radius and change-triggered rescreening."""
    basis, atoms = CASES[name]
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    x = mol.atom_coords()
    frame, h0 = initial_frame(mol)
    h = h0.copy()
    ref = None
    calls = 0
    start = time.monotonic()

    def point(reselect):
        nonlocal calls
        now = mol.set_geom_(x, unit='Bohr', inplace=False)
        z = evaluate(driver(reference(now)), ref, gradient=True, refresh=reselect)
        calls += 1
        print(json.dumps(dict(step=step, calls=calls, dynamic=ref is None or reselect,
                              energy=z.energy, gmax=float(np.max(abs(z.gradient))),
                              changes=list(z.changes), overlap=z.min_overlap, xyz=x.tolist(),
                              seconds=time.monotonic()-start)), flush=True)
        return z

    pending_change = False
    for step in range(25):
        outside = ref is not None and np.max(np.linalg.norm(x-origin, axis=1)) >= radius
        # A changed selection observed in a frozen step is a reason to refresh
        # at the next geometry. A large move is known before evaluating it.
        dynamic = (ref is None or mode == 'dynamic' or
                   (mode == 'adaptive' and (outside or pending_change)))
        z = point(dynamic and ref is not None)
        if not dynamic:
            terminal = np.max(abs(z.gradient)) < tolerance
            if terminal or (mode == 'radius' and outside):
                z = point(True)
                dynamic = True
        pending_change = not dynamic and bool(z.changes)
        if dynamic:
            ref, origin = z.selection, x.copy()
            if np.max(abs(z.gradient)) < tolerance:
                if torsion:
                    torsion_curvature(mol, x)
                return
        g = frame.T @ z.gradient.ravel()
        # Never use a gradient difference spanning a change of energy definition.
        if dynamic and z.changes:
            h = h0.copy()
        elif step:
            y = g-previous
            if y @ s > 1.e-14:
                hs = h @ s
                h += np.outer(y, y)/(y @ s) - np.outer(hs, hs)/(s @ hs)
        previous = g
        s = -np.linalg.solve(h, g)
        displacement = (frame @ s).reshape(-1, 3)
        s *= min(1., .04/np.linalg.norm(displacement, axis=1).max())
        x += (frame @ s).reshape(-1, 3)
    raise RuntimeError('No rescreened stationary point within 25 steps')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('mode', choices=['dynamic', 'terminal', 'radius', 'adaptive'])
    parser.add_argument('--radius', type=float, default=.025, help='Maximum atom displacement (bohr)')
    parser.add_argument('--torsion', action='store_true', help='Check the methanol stationary point')
    args = parser.parse_args()
    if args.torsion and args.case not in ('methanol', 'eclipsed'):
        parser.error('--torsion requires methanol or eclipsed')
    trajectory(args.case, args.mode, radius=args.radius, torsion=args.torsion)
