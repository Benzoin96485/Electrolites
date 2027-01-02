"""Finite Gaussian moments from real-space vector potentials and field energies."""
import argparse
import json

import numpy as np
from pyscf.data import nist

from electrolites import mp2_rotation as rot
from .mp2_gaussian_moments import gaussian, grid
from .mp2_rotation import inertia
from .mp2_shielding import (AXIS, MODELS, ORIGIN, POINT, SPIN, _basis, mp2_shielding, ri,
                            slopes, system)


def operators(m, gauge, axis, point, origin, width, level, spin):
    """Project the vector potential and its first London derivative on a real grid."""
    xyz, w, ao = grid(m, level, 1)
    _, _, a = gaussian(xyz-point, width, SPIN)
    basis = ao[0]
    weight = basis.T*w
    p = np.einsum('gx,xgi->gi', a, ao[1:])
    v = weight @ p
    first = -.5j*(v-v.T)
    # The rotor couples through the local paramagnetic operator alone.
    mixed = np.zeros(v.shape)
    if not spin:
        external = .5*np.cross(axis, xyz-origin)
        cross = np.einsum('gx,gx->g', external, a)
        mixed += weight @ (cross[:, None]*basis)
    if gauge == 'giao':
        # phi_j = exp(i B f_j) chi_j. For the derivative of <i|A.p|j>,
        # add (f_j - f_i) A.grad(chi_j) and chi_j A.grad(f_j).
        slices = m.aoslice_by_atom()
        centers = np.repeat(m.atom_coords(), slices[:, 3]-slices[:, 2], axis=0)
        gradient = -.5*np.cross(axis, centers-origin)
        phase = xyz @ gradient.T-np.sum(gradient*centers, axis=1)
        mixed += weight @ (phase*p+basis*(a @ gradient.T))
        mixed -= (weight*phase.T) @ p

    def probe(c, step):
        return step*first+.5*step**2*(mixed+mixed.T)
    return probe


def check(model='scs', label='water', frozen=1, gauge='giao', *, target='atom',
          width=2.5, level=4, step=.003, gpu=False):
    method, auxbasis, os, ss = MODELS[model]
    m = system(label)
    mf = ri.solve(m, method=method)
    ref = mf.to_gpu() if gpu else mf
    options = dict(auxbasis=auxbasis, c_os=os, c_ss=ss, frozen=frozen)
    spin = target == 'spin'
    site = 1
    if spin:
        mass = np.asarray(m.atom_mass_list(isotope_avg=True))
        mass[site] = 2.01410177812
        x = rot.spin_rotation(ref, atoms=[site], gauge='london' if gauge == 'giao' else 'common',
                              g_factors={site: .8574382338}, mass=mass,
                              magnetization={site: width}, **options)
        origin = point = m.atom_coord(site)
        axis = inertia(m, mass)[1] @ AXIS
        norm = np.linalg.norm(axis)
        axis /= norm
        scale = -.8574382338*nist.ALPHA**2*nist.E_MASS/nist.PROTON_MASS
        scale *= norm*nist.HARTREE2J/(nist.PLANCK*1.e3)
    else:
        point = m.atom_coord(site) if target == 'atom' else POINT
        probes = dict(atoms=[site]) if target == 'atom' else dict(points=point)
        x = mp2_shielding.kernel(ref, origin='giao' if gauge == 'giao' else ORIGIN,
                                 magnetization=width, **probes, **options)
        origin, axis, scale = ORIGIN, AXIS, nist.ALPHA**2*1.e6
    probe = operators(m, gauge, axis, point, origin, width, level, spin)
    f = slopes(mf, gauge, auxbasis, frozen, _basis(m), origin, axis, probe)
    y = (4*f(step/2)-f(step))/3*scale
    out = dict(model=model, label=label, frozen=frozen, gauge=gauge, gpu=gpu, target=target,
               width=width, level=level, step=step)
    for key, value in [('scf', y[0]), ('corr', os*y[1]+ss*y[2])]:
        if spin:
            projected = SPIN @ x['electronic_'+key][0] @ AXIS
        else:
            projected = AXIS @ x[key][0] @ SPIN
        out[key+'_value'] = float(value)
        out[key] = float(abs(projected-value))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', choices=MODELS, default='scs')
    cli.add_argument('--label', default='water')
    cli.add_argument('--frozen', type=int, default=1)
    cli.add_argument('--gauge', choices=('giao', 'common'), default='giao')
    cli.add_argument('--target', choices=('atom', 'point', 'spin'), default='atom')
    cli.add_argument('--width', type=float, default=2.5)
    cli.add_argument('--level', type=int, default=4)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    print(json.dumps(check(**vars(args)), allow_nan=False))
