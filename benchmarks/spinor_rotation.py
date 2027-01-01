"""Rigid rotations from displaced Gaussian centers and independent spinor response."""
import argparse
import json

import numpy as np
import scipy.linalg as la
from scipy.spatial.transform import Rotation
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import magnetizability as mg, spinor_rotation as rot, x2c_spinor as sp
from electrolites._population import host
from .spinor_ssc import _molecule, _state
from .spinor_magnetism import _spherical
from .spinor_response import explicit

_PAULI = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], np.diag([1., -1.])])


def _max(a):
    return float(np.max(abs(a)))


def angular(m, center, step=.001):
    """Differentiate exact finite rotations using [J,sigma.p]=0.

    A rotation acts on AO centers, spherical components and the Pauli
    index. The small-small overlap uses 2T because sigma.p commutes with
    a simultaneous spatial and spin rotation.
    """
    def displaced(axis, t):
        r = Rotation.from_rotvec(t*np.eye(3)[axis]).as_matrix()
        x = (m.atom_coords()-center) @ r.T+center
        n = m.set_geom_(x, unit='Bohr', inplace=False, symmetry=False)
        # Act on orbitals, so that phi_new(r') = phi_old(R^-1 r').
        d = m.ao_rotation_matrix(r.T)
        u = np.cos(.5*t)*np.eye(2)-1j*np.sin(.5*t)*_PAULI[axis]
        return la.block_diag(np.kron(u, gto.intor_cross('int1e_ovlp', m, n) @ d),
                             np.kron(u, 2*gto.intor_cross('int1e_kin', m, n) @ d))

    j = np.array([sum(1j*w*displaced(k, step*a)/(12*step)
                      for w, a in zip([1, -8, 8, -1], [-2, -1, 1, 2], strict=True))
                  for k in range(3)])
    # (sigma.p) S_i (sigma.p) = p_i sigma.p - S_i p^2
    grad = m.intor('int1e_ipovlpip').reshape(3, 3, m.nao, m.nao)
    s = np.stack([la.block_diag(.5*np.kron(sig, m.intor('int1e_ovlp')),
                  sum(np.kron(b, g) for b, g in zip(_PAULI, gx, strict=True))
                  - np.kron(sig, m.intor('int1e_kin'))) for sig, gx in zip(_PAULI, grad, strict=True)])
    return j-s, s


def _classical(m, x):
    """Direct point-charge velocities and Biot–Savart fields."""
    b, n = np.zeros((3, 3)), np.zeros((len(x.atoms), 3, 3))
    coords, z = m.atom_coords(), m.atom_charges()
    for j in range(3):
        omega = x.inverse_inertia[:, j]
        currents = np.cross(omega, coords-x.center)*z[:, None]
        b[:, j] = mg.PROTON_MASS*np.cross(coords-x.center, currents).sum(axis=0)
        for t, k in enumerate(x.atoms):
            d = coords[k]-coords
            keep = np.arange(m.natm) != k
            weights = np.linalg.norm(d[keep], axis=1)**-3
            n[t, :, j] = weights @ np.cross(currents[keep], d[keep])
    scale = -x.g_factors*mg.AU2KHZ/(2*mg.PROTON_MASS*x.speed**2)
    return b, n*scale[:, None, None]


def check(label, *, speed=12., gpu=False, negative=True, exponent=0., step=.001):
    s = _state(label, gpu, speed)
    m = s.mol
    x = s.rotation(magnetization='point' if exponent == 0. else exponent,
                   negative=negative, density=True)
    g, c = x.rotational_g, x.spin_rotation
    b, n = _classical(m, x)
    l, spin = angular(m, x.center)
    la1, sa1 = rot._angular(s._system, x.center)
    _, _, field, nuclear = _spherical(m, x.speed, x.center, x.zeta)
    p = np.concatenate([field, *nuclear])
    t = np.vstack(m.sph2spinor_coeff())
    u = la.block_diag(t, t)
    # Solve only the angular perturbations in a spherical-spinor RPA.
    op = u.conj().T @ np.concatenate([l, spin]) @ u
    _, d = explicit(s, 0., negative, op)
    probe = u @ p @ u.conj().T
    alpha = -np.einsum('aij,bji->ab', probe, d)
    scale = x.g_factors[:, None, None]*mg.AU2KHZ/(2*mg.PROTON_MASS)
    data = dict(label=label, speed=speed, negative=negative, gpu=gpu, exponent=exponent,
                orbital=_max(host(la1)-l), spin=_max(host(sa1)-spin),
                g_nuc=_max(b-host(g.nuclear)), C_nuc=_max(n-host(c.nuclear)),
                density=_max(d[:3]+d[3:]+host(x.rkb_density)), residual=x.residual,
                reciprocity=x.reciprocity_error)
    for a, key in enumerate(['orbital', 'spin']):
        block = alpha[:, 3*a:3*a+3] @ x.inverse_inertia
        data['g_'+key] = _max(-2*mg.PROTON_MASS*block[:3]-host(getattr(g, key)))
        data['C_'+key] = _max(scale*block[3:].reshape(-1, 3, 3)-host(getattr(c, key)))
    if negative:
        v = np.array([.63, -.38, .74])
        dh = -np.einsum('a,aij->ij', v, l+spin)
        dms = []
        for a in (-2, -1, 1, 2):
            y = sp._kernel(s._system, False, s.density, 1.e-13, 2.e-11, 100,
                           s._system.xp.asarray(a*step*dh))
            dms.append(host(y.rkb_density))
        fd = np.einsum('n,nij->ij', [1., -8., 8., -1.], dms)/(12*step)
        data['velocity'] = _max(fd-np.einsum('a,aij->ij', v, host(x.rkb_density)))
        data['slopes'] = _max(np.einsum('aij,ji->a', probe, fd)-(alpha[:, :3]+alpha[:, 3:])@v)
    return data


def hydrogen_fluoride(basis='sto-3g', *, gpu=False):
    """Nuclear terms in DIRAC's HF example. Electronic terms depend on the basis."""
    m = gto.M(atom='F 0 0 0; H 0 0 .917', basis=basis, verbose=0)
    s = sp.solve(m, gpu=gpu, conv_tol=1.e-13, conv_tol_grad=1.e-10)
    x = s.rotation([0], g_factors={'F': 5.257736})
    values = {}
    for k in ('nuclear', 'positive_orbital', 'positive_spin', 'negative_orbital',
              'negative_spin', 'electronic', 'total'):
        values[k] = [float(getattr(x.rotational_g, k)[0, 0]),
                     -float(getattr(x.spin_rotation, k)[0, 0, 0])]
    return dict(label='HF', basis=basis, gpu=gpu, mass=x.mass.tolist(), values=values)

def nonrelativistic(label, *, c=60., gpu=False):
    """Direct imaginary RHF density response at the common center of mass."""
    m = _molecule(label)
    mf = scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    if not mf.converged:
        raise ArithmeticError('RHF reference failed to converge')
    _, center, inverse, _ = mg._inertia(m, None)
    _, g = mg._g_factors(m, range(m.natm), None)
    with m.with_common_orig(center):
        l = m.intor_asymmetric('int1e_cg_irxp', 3)
    pso = []
    for r in m.atom_coords():
        with m.with_rinv_origin(r):
            pso.append(m.intor_asymmetric('int1e_prinvxp', 3))
    k = m.nelectron//2
    o, v = mf.mo_coeff[:, :k], mf.mo_coeff[:, k:]
    size = v.shape[1]*k
    d = mf.mo_energy[k:, None]-mf.mo_energy[:k]

    def density(a):
        y = v @ a.reshape(-1, v.shape[1], k) @ o.T
        return 2*(y-y.swapaxes(1, 2))

    # Angular velocity enters as -L. The imaginary antisymmetric density
    # has zero Coulomb potential, so only the exchange response is needed.
    y = density(np.eye(size))
    jac = np.diag(d.ravel())-.5*(v.T @ mf.get_k(dm=y, hermi=0) @ o).reshape(size, size).T
    f = (v.T @ l @ o).reshape(3, size)
    dm = density(np.linalg.solve(jac, -f.T).T)
    gref = -mg.PROTON_MASS*np.einsum('aij,bji->ab', l, dm) @ inverse
    scale = g[:, None, None]*(mg.AU2KHZ*nist.ALPHA**2/(2*mg.PROTON_MASS))
    cref = scale*(np.einsum('kaij,bji->kab', pso, dm) @ inverse)
    errors = []
    for speed in c*2.**np.arange(4):
        x = _state(label, gpu, float(speed)).rotation(magnetization='point')
        errors.append((host(x.rotational_g.electronic)-gref,
                       host(x.spin_rotation.electronic)*(nist.ALPHA*speed)**2-cref))
    weights = la.solve((.25**np.arange(4))[None, :]**np.arange(4)[:, None], [1., 0., 0., 0.])
    return dict(label=label, c=c, gpu=gpu,
                errors=[list(map(_max, row)) for row in errors],
                extrapolated=[_max(np.einsum('k,k...->...', weights, np.stack(col)))
                              for col in zip(*errors, strict=True)],
                g_electronic=gref.tolist(), C_electronic=cref.tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', choices=['HeH', 'LiH', 'water', 'H2'], default='water')
    p.add_argument('--gpu', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--limit', action='store_true')
    mode.add_argument('--hf', metavar='BASIS')
    mode.add_argument('--positive', action='store_true')
    args = p.parse_args()
    if args.limit:
        data = nonrelativistic(args.label, gpu=args.gpu)
    elif args.hf:
        data = hydrogen_fluoride(args.hf, gpu=args.gpu)
    else:
        data = check(args.label, gpu=args.gpu, negative=not args.positive)
    print(json.dumps(data))
