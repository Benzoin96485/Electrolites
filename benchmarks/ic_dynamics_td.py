"""Local excited-state LVC slopes from aligned displaced energies.

    python -m benchmarks.ic_dynamics_td h3-s h3-t nh3-s --gpu
"""
import argparse
import json

import numpy as np
from pyscf.data import nist

from electrolites import nonradiative as nr
from .ic_subspace import CASES, groups, solve


def _rotation(td, other, name, etf):
    # A single polar rotation of the full overlap, including off-block
    # entries. Use none of the precomputed intergroup gradient or NAC data.
    s = nr.ic_transport(td, other, *groups(name), etf=etf)['overlap']
    u, sigma, vh = np.linalg.svd(s)
    if sigma.min() < .99:
        raise RuntimeError('lost the excited-state space')
    return vh.T @ u.T


def numerical(td, name, model, step):
    """Differentiate the transported total Hamiltonian along each selected axis."""
    mol = td.mol
    roots = np.array(model['roots'])-1
    wn = nist.HARTREE2WAVENUMBER
    matrices = []
    for f, mode in zip(model['frequency'], model['modes']):
        axis = mode*np.sqrt(wn/(f*nist.AMU2AU))
        values = []
        for sign in (-1., 1.):
            moved = mol.set_geom_(mol.atom_coords()+sign*step*axis, unit='Bohr', inplace=False)
            other = solve(name, moved)
            r = _rotation(td, other, name, model['etf'])
            e = other.e[roots]+(other._scf.e_tot-td._scf.e_tot)
            values.append(r.T @ np.diag(e) @ r)
        matrices.append((values[1]-values[0])*(wn/(2*step)))
    return np.stack(matrices, axis=-1)


def check(name, *, gpu=False, etf=True, levels=12, fd=True):
    td = solve(name)
    roots = sum(groups(name), ())
    modes = (0, 1, 2) if CASES[name][0] == 'h3' else (1, 2)
    # Use one common Hessian to hold degenerate mode axes fixed across devices.
    opts = dict(roots=roots, modes=modes, hessian=td._scf.Hessian().kernel(), etf=etf,
                time_fs=np.arange(0., 20.1, 1.), levels=levels)
    initial = np.array([.5, .5j, -.5j, .5])
    model = nr.ic_dynamics_from_td(td, initial=initial, **opts)
    row = dict(case=name, spin=model['spin'], coupling_model=model['coupling_model'],
               etf=etf, levels=levels, roots=roots, modes=modes,
               frequency=model['frequency'].tolist(), population=model['population'][-1].tolist(),
               norm=model['max_norm_error'], energy=model['max_energy_drift'],
               boundary=model['boundary_population'].max(axis=0).tolist(),
               min_purity=float(model['purity'].min()))
    if fd:
        a, b = (numerical(td, name, model, step) for step in (.004, .002))
        row['slope_errors'] = [float(abs(model['slopes']-x).max()) for x in (a, b, (4*b-a)/3)]
    if gpu:
        other = solve(name, gpu=True)
        r = _rotation(td, other, name, etf)
        dev = nr.ic_dynamics_from_td(other, initial=r @ initial, spectral_backend='gpu', **opts)
        if dev['backend'] != 'gpu' or dev['spectral_backend'] != 'gpu':
            raise RuntimeError('expected CUDA electronic and vibronic calculations')
        transformed = np.einsum('ia,ijm,jb->abm', r, dev['slopes'], r)
        dh = r.T @ dev['hamiltonian'] @ r-model['hamiltonian']
        row['gpu_errors'] = dict(hamiltonian=float(abs(dh).max()),
                                 slopes=float(abs(transformed-model['slopes']).max()),
                                 density=float(abs(r.T @ dev['electronic_density'] @ r
                                                   - model['electronic_density']).max()))
        for key in ('purity', 'coordinate', 'momentum', 'occupation', 'autocorrelation'):
            row['gpu_errors'][key] = float(abs(dev[key]-model[key]).max())
        # Distinguish changes in the electronic solution from numerical
        # error in the propagation by replaying the same Hamiltonian on CPU.
        replay = nr.ic_dynamics(dev['frequency'], dev['time_fs'], levels=levels, initial=r @ initial,
                                hamiltonian=dev['hamiltonian'], slopes=dev['slopes'])
        keys = ('electronic_density', 'purity', 'coordinate', 'momentum', 'occupation', 'autocorrelation')
        row['fixed_model_error'] = float(max(abs(dev[k]-replay[k]).max() for k in keys))
    return row


def verify(row):
    # Energies/slopes (cm^-1) and dimensionless observables have different
    # scales. A fresh electronic solution is allowed to change the model.
    if row['slope_errors'][-1] > .001:
        raise RuntimeError('check displaced Hamiltonian derivatives')
    if 'gpu_errors' in row:
        e = row['gpu_errors']
        if max(e['hamiltonian'], e['slopes']) > .005:
            raise RuntimeError('check electronic energies, gradients and root alignment')
        if max(v for k, v in e.items() if k not in ('hamiltonian', 'slopes')) > 1.e-4:
            raise RuntimeError('check projected molecular trajectories')
        if row['fixed_model_error'] > 1.e-9:
            raise RuntimeError('CPU and CUDA give different dynamics for the same model')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='+', choices=CASES)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--no-etf', action='store_true')
    p.add_argument('--levels', type=int, default=12)
    arg = p.parse_args()
    for name in arg.names:
        r = check(name, etf=not arg.no_etf, levels=arg.levels, gpu=arg.gpu)
        print(json.dumps(r, allow_nan=False), flush=True)
        verify(r)
