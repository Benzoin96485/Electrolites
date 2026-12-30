"""Diagnose the ORCA 7.0.0 RHF window gradient using exported relaxed densities.

This benchmark leaves the parent energy and production gradients unchanged.
It tests a fixed change to the source of the orbital equation against
three observables, including independent HCN predictions.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import tdscf

from .eom_population import _read_pair
from .td_window_grad import _for_matching, solve
from .td_window_grad_orca import ARCHIVE, molecule, replay
from .triplet_grad import dipole
from electrolites import td_window_grad, triplet_grad

DENSITIES = ARCHIVE.with_suffix('.npz')


def export(directory, path):
    """Use the ORCA overlap, electron count and printed moment as AO checks."""
    data = json.loads(ARCHIVE.read_text())
    matrices = {}
    for key, row in data['cases'].items():
        window, name = key.split('/')
        method, state, _ = name.split('-')
        if method != 'hf':
            continue
        mol = molecule(window)
        label = 'cispre.'+('singlet' if state[0] == 's' else 'triplet')+'.iroot1'
        _, blocks = _read_pair(directory/key/'0', mol, 'RHF', label)
        dm = blocks.sum(axis=0)
        if not np.allclose(dipole(mol, dm), row['dipole'], rtol=0., atol=1.e-7):
            raise ValueError(f'{key}: unexpected exported density or dipole')
        matrices[key] = dm[np.tril_indices(mol.nao)]
    np.savez_compressed(path, **matrices)


def _source(roots, result, dm):
    """Test the charge-channel residual in the full canonical MO basis."""
    mf, mol = roots._scf, roots.mol
    no = mol.nelectron//2
    c = mf.mo_coeff
    o, v = c[:, :no], c[:, no:]
    sc = mf.get_ovlp() @ c
    # Remove the parent particle/hole density from the diagonal blocks.
    # This recovers the same-sector rotation density D directly from dm.
    d = sc.T @ result['difference'] @ sc
    x, y = _for_matching(roots).xy[0]
    p, m = (x+y).T, (x-y).T
    do = d[:no, :no] + p.T @ p + m.T @ m
    dv = d[no:, no:] - p @ p.T - m @ m.T
    corr = o @ do @ o.T + v @ dv @ v.T
    # Independent conventional PySCF singlet A+B and J,K integrals.
    a, b = tdscf.rhf.get_ab(mf)
    h = (a+b).reshape(no*(mol.nao-no), -1)
    j, k = mf.get_jk(mol, corr)
    jk = np.stack([(o.T @ f @ v).ravel() for f in (j, k)], axis=1)
    delta = sc.T @ (dm-result['density']) @ sc
    observed = h @ (2*delta[:no, no:]).ravel()
    # Fixed diagnostic hypothesis for *all* windows and both molecules.
    target = jk @ [3., -1.]
    dz = np.linalg.solve(h, target).reshape(no, -1).T
    fit = None
    if np.linalg.norm(jk) > 1.e-4 and np.linalg.cond(jk) < 100:
        fit = np.linalg.lstsq(jk, observed, rcond=None)[0].tolist()
    stats = dict(diagonal_error=float(max(abs(delta[:no, :no]).max(), abs(delta[no:, no:]).max())),
                 source=float(abs(observed).max()), source_error=float(abs(observed-target).max()),
                 fit=fit)
    return dz, stats


def predict(roots, dm, ref, numerical):
    """Propagate the proposed RHS shift to density, gradient and dipole."""
    mf, mol = roots._scf, roots.mol
    result = td_window_grad.analyze(roots)
    dz, stats = _source(roots, result, dm)
    no = mol.nelectron//2
    o, v = mf.mo_coeff[:, :no], mf.mo_coeff[:, no:]
    z = v @ dz @ o.T
    change = .5*(z+z.T)
    j, k = mf.get_jk(mol, z+z.T)
    dw = o @ (o.T @ (j-.5*k) @ o) @ o.T + v @ (dz*mf.mo_energy[:no]) @ o.T
    # The transition is unchanged, so only terms linear in delta Z remain.
    zero = np.zeros_like(z)

    def force_terms(d, w):
        return triplet_grad._cpu_integrals(roots, mf.make_rdm1(), d, zero, zero, w, ((1., 0.),))

    shift = force_terms(change, .5*(dw+dw.T))-force_terms(zero, zero)
    g, mu = result['gradient'].ravel(), dipole(mol, result['density'])
    stats.update(gradient_error=float(abs(g-ref['gradient']).max()),
                 dipole_error=float(abs(mu-ref['dipole']).max()),
                 predicted_gradient_error=float(abs(g+shift.ravel()-ref['gradient']).max()),
                 predicted_dipole_error=float(abs(dipole(mol, result['density']+change)
                                                  -ref['dipole']).max()),
                 predicted_density_error=float(abs(result['density']+change-dm).max()))
    if 'fd_gradient' in numerical:
        stats.update(gradient_fd_error=float(abs(g-numerical['fd_gradient']).max()),
                     dipole_fd_error=float(abs(mu-numerical['fd_dipole']).max()))
    return stats


def audit(keys=None):
    data = json.loads(ARCHIVE.read_text())
    with np.load(DENSITIES) as archive:
        for numerical in replay(data):
            key = numerical['name']
            window, name = key.split('/')
            method, target, approx = name.split('-')
            if method != 'hf' or (keys and key not in keys):
                continue
            ref = data['cases'][key]
            mol = molecule(window)
            dm = np.zeros((mol.nao, mol.nao))
            dm[np.tril_indices(mol.nao)] = archive[key]
            dm += np.tril(dm, -1).T
            roots = solve(mol, method, target[0] == 's', approx.endswith('tda'), window=ref['orbwin'])
            yield dict(name=key, **predict(roots, dm, ref, numerical))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.export is not None:
        if args.output is None:
            parser.error('--export requires --output')
        export(args.export, args.output)
    else:
        for result in audit():
            print(json.dumps(result, allow_nan=False), flush=True)
