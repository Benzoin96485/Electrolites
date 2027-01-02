"""Dense occupied-virtual current matrix and Casida modes for a meta-GGA."""
import argparse
import json

import numpy as np
from pyscf import dft, gto
from scipy.linalg import block_diag

from .polar_ri_odd import FREQ, NH2, WATER, modes, mp, spectral, system

CASES = [('tpss', 0), ('tpssh', 1), ('r2scan', 1)]


def solve(method, xc, spin):
    if method != 'exact':
        return system(method == 'ri-j', xc, spin)
    m = gto.M(atom=NH2 if spin else WATER, unit='bohr', basis='sto-3g', spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(m, xc=xc)
    mf.grids.atom_grid, mf.grids.prune = (20, 50), None
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if not mf.converged:
        raise RuntimeError('unconverged reference')
    return mf


def correction(mf):
    """Assemble the A-B contribution from products of MO transition currents."""
    coords, weights = mf.grids.coords, mf.grids.weights
    phi = dft.numint.eval_ao(mf.mol, coords, deriv=1)
    restricted = mf.mo_occ.ndim == 1
    factor = 2 if restricted else 1
    orbitals = [(mf.mo_coeff, mf.mo_occ)] if restricted else zip(mf.mo_coeff, mf.mo_occ)
    densities, currents = [], []
    for c, w in orbitals:
        o, v = (phi @ c[:, mask] for mask in (w > 0, w == 0))
        j = o[0, :, :, None]*v[1:, :, None, :]-v[0, :, None, :]*o[1:, :, :, None]
        currents.append(j.reshape(3, len(coords), -1))
        rho = np.sum(o[0]**2, axis=-1)
        grad = 2*np.sum(o[1:]*o[0], axis=-1)
        tau = .5*np.sum(o[1:]**2, axis=(0, 2))
        densities.append(factor*np.vstack((rho, grad, tau)))
    x = np.array(densities)
    potential = mf._numint.eval_xc_eff(mf.xc, x[0] if restricted else x, deriv=1,
                                        xctype='MGGA', spin=int(not restricted))[1]
    blocks = []
    for rho, v, j in zip(x[:, 0], potential.reshape(x.shape)[:, 4], currents):
        u = np.divide(v*weights, rho, out=np.zeros_like(v), where=rho > 1.e-12)
        blocks.append(-.5*factor*np.einsum('xgi,g,xgj->ij', j, u, j, optimize=True))
    return block_diag(*blocks)


def dense(mf):
    m = mf.mol
    q = m.intor('int1e_rr', comp=9)[[0, 4, 8, 1, 2, 5]]
    operators = np.concatenate((m.intor('int1e_r', comp=3), q))
    return modes(mf, odd_correction=correction(mf), operators=operators)


def check(method='exact', xc='tpss', spin=0, *, gpu=False, frequencies=FREQ):
    mf = solve(method, xc, spin)
    data = dense(mf)
    canonical = mp.velocity_polarizability(mf)['velocity_static']
    if gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401

        xc_omega.apply()
        mf = mf.to_gpu()
    errors = {}
    for z in frequencies:
        result = mp.polarizability(mf, z, velocity=True, tau='dobson')
        ref = spectral(data, z)
        r = ref.pop('dipole_dipole')
        ref['length_velocity'] = ref['length_velocity'][:3]
        ref.update(dipole_dipole=r[:3, :3], dipole_quadrupole=r[:3, 3:],
                   quadrupole_dipole=r[3:, :3], quadrupole_quadrupole=r[3:, 3:])
        for k, x in ref.items():
            errors[k] = max(errors.get(k, 0.), float(abs(x-result[k]).max()))
        errors['residual'] = max(errors.get('residual', 0.), result['velocity_residual'],
                                 result['residual'])
    change = float(abs(canonical-ref['velocity_static']).max())
    return dict(method=method, xc=xc, spin=spin, gpu=gpu, momentum_change=change, **errors)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--method', choices=('exact', 'ri-j', 'ri-jk'), default='exact')
    cli.add_argument('--xc', default='tpss')
    cli.add_argument('--spin', type=int, choices=(0, 1), default=0)
    cli.add_argument('--gpu', action='store_true')
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
