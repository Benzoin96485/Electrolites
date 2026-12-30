"""Check NH2 harmonic Raman tensors directly along each mass-weighted mode.

python -m benchmarks.utd_raman_modes --fd
python -m benchmarks.utd_raman_modes --full --fd --gpu
"""
import argparse
import json

import numpy as np
from pyscf import gto
from pyscf.data import nist

from .utd_cpcm import solve
from .utd_hessian import overlap
from electrolites import utd_response, vibrations

# A C2v stationary point of the first spin-conserving excitation in each model.
# Coordinates (0, +/- y, z) in bohr, N at the origin.
STATIONARY = {'tda': (1.79619752682, .52645823231), 'tdhf': (1.79113854098, .546270008073)}


def benchmark(*, full=False, gpu=False, fd=False):
    y, z = STATIONARY['tdhf' if full else 'tda']
    mol = gto.M(atom=[('N', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))],
                unit='bohr', basis='def2-svp', spin=1, verbose=0)
    mass = [14.007, 1.008, 1.008]

    def compute(geometry):
        return solve(geometry, tda=not full, eps=None, roots=6, gpu=gpu)

    td = compute(mol)
    r = utd_response.raman(td, mass=mass, laser_nm=532.)
    isotope = vibrations.raman_modes(mol, r['hessian'], r['derivative'], mass=[14.007, 2.014, 2.014])
    gradient = float(abs(r['gradient']).max())
    if gradient > 1.e-7 or min(r['frequency']) <= 0.:
        raise RuntimeError('not an excited-state minimum')
    out = dict(full=full, gpu=gpu, gradient=gradient, gap=r['separation'],
               energy=r['energy'], excitation=r['excitation'])
    for key in ('frequency', 'activity', 'depolarization', 'stokes', 'tensor'):
        out[key] = r[key].tolist()
    for key in ('frequency', 'activity'):
        out['nd2_'+key] = isotope[key].tolist()
    if fd:
        scores = []

        def displaced(vector):
            other = compute(mol.set_geom_(mol.atom_coords()+vector, unit='bohr', inplace=False))
            scores.append(overlap(td, other, 1))
            return utd_response.polarizability(other)

        def central(h):
            return np.array([displaced(h*v)-displaced(-h*v) for v in r['modes']])*nist.BOHR**2/(2*h)

        a, b = central(.002), central(.001)
        t = (4*b-a)/3.
        # Use diagonal differences and the three independent off-diagonal entries.
        diag = t.diagonal(axis1=1, axis2=2)
        mean = diag.sum(axis=1)/3.
        gamma2 = .5*((diag-np.roll(diag, 1, axis=1))**2).sum(axis=1)
        gamma2 += 3.*(t[:, [0, 1, 2], [1, 2, 0]]**2).sum(axis=1)
        activity = 45.*mean**2+7.*gamma2
        depol = 3.*gamma2/(45.*mean**2+4.*gamma2)
        out.update(minimum_overlap=min(scores), count=len(scores),
                   tensor_error=float(abs(t-r['tensor']).max()),
                   activity_error=float(abs(activity-r['activity']).max()),
                   depolarization_error=float(abs(depol-r['depolarization']).max()))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ('full', 'gpu', 'fd'):
        cli.add_argument('--'+flag, action='store_true')
    print(json.dumps(benchmark(**vars(cli.parse_args()))))
