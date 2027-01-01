"""Check moving-plane MP2 populations as derivatives of total energies.

At each new geometry or electric field, V is the AO matrix of a unit
potential on one side of a plane. Reoptimize RHF and run PySCF MP2 at
positive and negative potential strengths. No analytical density matrix,
amplitude derivative or response solver enters these energy calculations.
"""
import argparse
import json
from math import factorial

import numpy as np
from pyscf import mp, scf

from electrolites import eda_displacement as cd
from electrolites import mp2_density_motion as md

from .mp2_density_motion_orca import FIELD, contract
from .mp2_vcd import solve
from .spinor_hessian import molecule


def potential(mol, fraction):
    """Recover the AO operator from independent symmetric test matrices."""
    xyz = mol.atom_coords()
    vec = xyz[1]-xyz[0]
    i, j = np.triu_indices(mol.nao)
    a = np.zeros((len(i), mol.nao, mol.nao))
    k = np.arange(len(i))
    a[k, i, j] += .5
    a[k, j, i] += .5
    p = cd.project(mol, a, [fraction*np.linalg.norm(vec)], origin=xyz[0], axis=vec)
    result = np.empty((mol.nao, mol.nao))
    result[i, j] = result[j, i] = p.charge[:, 0]
    return result


def _weights(radius, degree):
    nodes = np.arange(-radius, radius+1)
    rhs = np.zeros(len(nodes))
    rhs[degree] = factorial(degree)
    w = np.linalg.solve(nodes[None, :]**np.arange(len(nodes))[:, None], rhs)
    return .5*(w+(-1)**degree*w[::-1])


def population(mol, op, seed, frozen, field, step):
    """Return the HF and correlation populations separately."""
    h = scf.hf.get_hcore(mol)+np.einsum('x,xij->ij', field, mol.intor('int1e_r', 3))
    values = []
    for sign in (-1., 1.):
        for k in (1, 2, 3):
            mf = solve(mol, h+k*step*sign*op, seed)
            corr = mp.MP2(mf, frozen=frozen).kernel()[0]
            values.append([mf.e_tot, corr])
    diff = np.asarray(values[3:])-np.asarray(values[:3])
    return (_weights(3, 1)[4:] @ diff)/step


def check(label='water', frozen=0, gpu=False, fraction=.43, field_step=.004,
          motion_step=.002, probe_step=.006):
    mol = molecule(label)
    xyz = mol.atom_coords()
    v = np.random.default_rng(88).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    mf = solve(mol)
    seed = mf.make_rdm1()
    frame = dict(origin=xyz[0], axis=xyz[1]-xyz[0])
    z = [fraction*np.linalg.norm(frame['axis'])]
    op = potential(mol, fraction)
    q = np.array([population(mol, op, seed, frozen, k*field_step*FIELD, probe_step)
                  for k in range(-4, 5)])
    displacements = []
    for k in (-2, -1, 1, 2):
        m = mol.set_geom_(xyz+k*motion_step*v, unit='Bohr', inplace=False)
        p = potential(m, fraction)
        displacements.append(population(m, p, seed, frozen, np.zeros(3), probe_step))
    change = np.array([1., -8., 8., -1.]) @ displacements/(12*motion_step)
    device = mf.to_gpu() if gpu else mf
    results = dict(label=label, frozen=frozen, gpu=gpu, field_step=field_step,
                   motion_step=motion_step, probe_step=probe_step)
    for corr, key in [(False, 'total'), (True, 'correlation')]:
        weights = np.array([0. if corr else 1., 1.])
        opts = dict(frozen=frozen, correlation_only=corr)
        m = md.kernel(device, [fraction], v, bond=(0, 1), fractional=True, **opts)
        e = md.electric(device, z, order=3, **frame, **opts)
        f = q @ weights
        stats = dict(static=float(abs(m.reference.charge[0]-f[4])),
                     motion=float(abs(m.derivative.charge[0, 0]-change @ weights)))
        for degree, name in enumerate(('first', 'second', 'third'), start=1):
            rate = (_weights(4, degree) @ (f-f[4]))/field_step**degree
            value = contract(getattr(e, name).charge, degree)[0]
            stats[name] = float(abs(value-rate))
        results[key] = stats
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', nargs='?', default='water')
    parser.add_argument('--frozen', type=int, default=0)
    parser.add_argument('--field-step', type=float, default=.004)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.label, args.frozen, args.gpu, field_step=args.field_step),
                     allow_nan=False))
