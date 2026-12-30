"""Reoptimized LR-C-PCM TDA derivatives and surface convergence."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf

from .tda_hessian import flat
from .triplet_grad import _polish
from electrolites import soc_td, tda_hessian
from electrolites._ic_subspace import _singles
from electrolites._population import host


ATOMS = {
    'water': 'O 0 0 0; H .1 .75 .52; H 0 -.78 .6',
    'lih': 'Li 0 0 0; H 0 0 1.6',
    'liwater': 'O 0 0 0; H .1 .75 .52; H 0 -.78 .6; Li .2 .1 -1.95',
}
METHODS = {'hf': 'rhf', 'lda': 'lda', 'vwn': 'lda,vwn', 'pbe': 'pbe', 'pbe0': 'pbe0',
           'cam': 'cam-b3lyp', 'tpss': 'tpss', 'tpssh': 'tpssh', 'm11': 'HYB_MGGA_X_M11,MGGA_C_M11'}
CASES = ['water-hf-s1', 'water-hf-s2', 'water-hf-t1', 'water-lda-s1', 'water-vwn-t1',
         'water-pbe-s1', 'water-pbe-t1', 'water-pbe0-s1', 'water-pbe0-t1', 'lih-hf-s1']


def reference(mol, method, spin, equilibrium, *, order=17, surface='ISWIG', level=1,
              eps=80.151, optical=1.3328**2):
    """Build a fresh cavity for each geometry. Use PySCF's full solvent TDA action."""
    mf = scf.RHF(mol) if method == 'hf' else dft.RKS(mol, xc=METHODS.get(method, method))
    if method != 'hf':
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    mf = mf.PCM()
    mf.with_solvent.set(eps=eps, lebedev_order=order, surface_discretization_method=surface)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    _polish(mf)
    td = mf.TDA(equilibrium_solvation=equilibrium)
    if not equilibrium:
        td.with_solvent.eps = optical
        td.with_solvent.build()
    td.singlet = spin == 's'
    n = mol.nelectron//2
    td.nstates = min(n*(mol.nao-n), 4)
    soc_td._dense(td, n, mol.nao-n, True, td.nstates, np, 1.e-10, use_action=True)
    return td


def overlap(td, other, state):
    """Spin-adapted determinant overlap with all displaced roots."""
    s = gto.intor_cross('int1e_ovlp', td.mol, other.mol)
    s = host(td._scf.mo_coeff).T @ s @ host(other._scf.mo_coeff)
    project = _singles(s, td.mol.nelectron//2, td.singlet)
    p = project(np.stack([host(x) for x, _ in other.xy]))
    values = abs(np.einsum('ia,kia->k', host(td.xy[state-1][0]), p))
    if values.argmax() != state-1 or values[state-1] < .95:
        raise RuntimeError(f'check displaced root identity {values}')
    return float(values[state-1])


def differences(td, state, build, directions, center, hessian, gradient, steps, energy_only=False,
                *, records=None):
    """Independent total energy differences and analytic gradient differences."""
    xyz = td.mol.atom_coords()
    d = np.asarray(directions)
    if energy_only:
        i, j = np.triu_indices(len(d), 1)
        d = np.vstack((d, d[i]+d[j]))
    h = d @ hessian
    targets = (d @ gradient.ravel(), (h*d).sum(axis=1), h)
    estimates = []
    minimum, changed = 1., 0
    for step in steps:
        energies, gradients = [], []
        for direction in d.reshape(-1, td.mol.natm, 3):
            e, g = [], []
            for sign in (1, -1):
                geom = xyz+sign*step*direction
                moved = build(td.mol.set_geom_(geom, unit='Bohr', inplace=False))
                match = overlap(td, moved, state)
                minimum = min(minimum, match)
                if getattr(td._scf, 'with_solvent', None) is not None:
                    changed += (len(td._scf.with_solvent.v_grids_n)
                                != len(moved._scf.with_solvent.v_grids_n))
                energy = float(moved._scf.e_tot) + float(moved.e[state-1])
                e.append(energy-center)
                if not energy_only:
                    g.append(tda_hessian.gradient(moved, state).ravel())
                if records is not None:
                    records.append(dict(direction=direction.ravel().tolist(), step=sign*step,
                                        overlap=match, energy=energy,
                                        gradient=None if energy_only else g[-1].tolist()))
            energies.append(e)
            if not energy_only:
                gradients.append((g[0]-g[1])/(2*step))
        plus, minus = np.asarray(energies).T
        second = (plus+minus)/step**2
        if energy_only:
            # Polarization identity for all mixed partials, using energies alone.
            n = len(hessian)
            matrix = np.diag(second[:n])
            matrix[i, j] = matrix[j, i] = .5*(second[n:]-second[i]-second[j])
            gradients = matrix
        estimates.append(((plus-minus)/(2*step), second, np.asarray(gradients)))
    estimates.append(tuple((4*b-a)/3 for a, b in zip(*estimates)))
    result = dict(steps=steps, directions=len(d), overlap=minimum, point_count_changes=changed)
    if energy_only:
        targets = (*targets[:2], hessian)
    labels = ('gradient_fd', 'curvature_fd' if energy_only else 'diagonal_fd', 'hessian_fd')
    for i, label in enumerate(labels):
        result[label] = [float(abs(estimate[i]-targets[i]).max()) for estimate in estimates]
    return result


def check(case, equilibrium, order=17, surface='ISWIG', level=1, fd=None, step=.001):
    system, method, root = case.split('-')
    state = int(root[1:])
    mol = gto.M(atom=ATOMS[system], basis='def2-svp', charge=int(system == 'liwater'), verbose=0)

    def build(m):
        return reference(m, method, root[0], equilibrium, order=order, surface=surface, level=level)

    start = perf_counter()
    td = build(mol)
    before = perf_counter()
    r = tda_hessian.analyze(td, state)
    finish = perf_counter()
    h = flat(r['hessian'])
    g = r['gradient']
    r.update(case=case, order=order, surface=surface, level=level, equilibrium=equilibrium,
             points=len(td._scf.with_solvent.v_grids_n), hessian=h.tolist(), gradient=g.tolist(),
             total_seconds=finish-start, hessian_seconds=finish-before,
             peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             translation=float(abs(h.reshape(mol.natm, 3, -1).sum(axis=0)).max()),
             rotation=max(float(abs(h @ np.cross(axis, mol.atom_coords()).ravel()
                                 - np.cross(axis, g).ravel()).max()) for axis in np.eye(3)))
    if fd:
        d = np.eye(len(h))
        if fd == 'direction':
            d = np.random.default_rng(245).normal(size=(1, len(h)))
            d /= np.linalg.norm(d)
        r.update(fd=fd, **differences(td, state, build, d, r['energy'], h, g,
                                      (step, step/2), energy_only=fd == 'energy'))
    return r


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['all', *CASES, 'liwater-hf-s1', 'liwater-pbe0-t1'])
    parser.add_argument('--equilibrium', action='store_true')
    parser.add_argument('--order', type=int, default=17)
    parser.add_argument('--surface', choices=['ISWIG', 'SWIG'], default='ISWIG')
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--fd', choices=['full', 'direction', 'energy'])
    parser.add_argument('--step', type=float, default=.001)
    args = parser.parse_args()
    for name in CASES if args.case == 'all' else [args.case]:
        print(json.dumps(check(name, args.equilibrium, args.order, args.surface,
                               args.level, args.fd, args.step), allow_nan=False), flush=True)
