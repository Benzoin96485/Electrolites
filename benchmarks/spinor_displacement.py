"""Independent spherical-spinor quadrature and finite electric fields."""
import argparse
import json

import numpy as np
from pyscf import lib, scf
from scipy.linalg import block_diag

from benchmarks.spinor_hessian import molecule
from benchmarks.x2c_spinor import full_rkb
from electrolites import spinor_displacement as sd
from electrolites import x2c_spinor as sp
from electrolites._population import host

LABELS = ('HeH', 'LiH', 'water', 'cart', 'H2+')
REAL = ('HeH', 'LiH', 'water', 'HBr')
AXIS = np.array([.36, -.48, .8])
ORIGIN = np.array([.1, -.15, .36])


def maxabs(x):
    return float(np.max(abs(x)))


def fields(label, gpu=False, speed=12., step=.00035):
    mol = molecule(label)
    direction = np.array([.48, .64, -.6])
    z = np.linspace(-7., 7., 49)
    options = dict(light_speed=speed, gpu=gpu, origin=ORIGIN, conv_tol=1.e-13,
                   conv_tol_grad=1.e-11 if speed else 3.e-10)
    field = np.array([.003, -.002, .001])
    ref = sp.solve(mol, field=field, **options)
    opts = dict(axis=AXIS, origin=ORIGIN)
    ground = sd.project(ref, z, **opts)
    dynamic = sd.kernel(ref, z, [0., .05, -.05], damping=.004, **opts)
    static = sd.kernel(ref, z, **opts)
    induced = static.induced.total
    x = mol.atom_coords()-ORIGIN
    pos = AXIS @ (mol.atom_charges()@x-ref.dipole(ORIGIN))

    def moved(k):
        s = sp.solve(mol, dm0=host(ref.density), field=field+k*step*direction, **options)
        return sd.project(s, z, **opts)

    states = [moved(k) for k in (-2, -1, 1, 2)]
    errors = {}
    for part in ('large', 'small', 'total'):
        for key in ('charge', 'density'):
            values = np.stack([getattr(getattr(s, part), key) for s in states])
            fd = np.array([1, -8, 8, -1]) @ values/(12*step)
            analytic = direction @ getattr(getattr(static.induced, part), key)
            errors[part+'_'+key] = maxabs(fd-analytic)
    return dict(label=label, gpu=gpu, speed=speed, small=float(ground.small.electrons),
                count=maxabs(ground.total.electrons-mol.nelectron),
                dipole=maxabs(ground.total.first_moment-pos),
                alpha=max(maxabs(static.defect), maxabs(dynamic.defect)),
                neutral=max(maxabs(induced.electrons), maxabs(dynamic.induced.total.electrons)),
                **errors)


def rule(order):
    # Independent product quadrature. Resolve the sharp Br core at z = 0.
    t, w = np.polynomial.legendre.leggauss(order)
    edges = np.array([0., .001, .005, .02, .08, .32, 1.28, 5.12, 22.])
    step = .5*np.diff(edges)
    x = (edges[:-1, None]+step[:, None]*(1+t)).ravel()
    weights = (step[:, None]*w).ravel()
    return np.r_[-x, x], np.r_[weights, weights]


def integrate(mol, densities, z, axis, origin, order):
    """Integrate independent libcint spinor amplitudes on oblique planes."""
    first = np.cross(axis, [0., 1., 0.])
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    x, w = rule(order)
    pts = (x[:, None, None]*first+x[None, :, None]*second).reshape(-1, 3)
    weights = np.outer(w, w).ravel()
    size = mol.nao_2c()
    ll, ss = densities[:, :size, :size], densities[:, size:, size:]
    out = np.zeros((2, len(ll), len(z)), dtype=complex)
    for j, distance in enumerate(z):
        for i in range(0, len(pts), 2048):
            section = slice(i, i+2048)
            coords = pts[section]+origin+axis*distance
            for k, name in enumerate(('GTOval_spinor', 'GTOval_sp_spinor')):
                a = mol.eval_gto(name, coords)
                matrix = sum(v.conj().T @ (weights[section, None]*v) for v in a)
                out[k, :, j] += np.einsum('xij,ji->x', (ll, ss)[k], matrix)
    return out


def planes(label, order, gpu=False):
    """Compare four-component ground and damped transition densities."""
    mol = molecule(label)
    ref = sp.solve(mol, gpu=gpu, light_speed=12., conv_tol_grad=1.e-11)
    r = ref.multipole(.053, damping=.007, origin=ORIGIN, density=True)
    matrices = np.concatenate([host(ref.rkb_density)[None], host(r.rkb_density)])
    z = np.array([-.4, .51, 1.4])
    a = sd.project(ref, z, rkb_density=matrices, axis=AXIS, origin=ORIGIN)
    u = np.vstack(mol.sph2spinor_coeff())
    w = block_diag(u, u)
    large, small = integrate(mol, w.conj().T @ matrices @ w, z, AXIS, ORIGIN, order)
    return dict(label=label, gpu=gpu, order=order, large=maxabs(large-a.large.density),
                small=maxabs(small-a.small.density), total=maxabs(large+small-a.total.density),
                imaginary=maxabs(a.total.density.imag),
                moments=maxabs(AXIS @ host(r.matrix)[:3]+a.total.first_moment[1:]))


def dhf(label, order, gpu=False):
    """Separate SCFs at physical c. Compare against a fresh PySCF four-spinor state."""
    m = molecule(label)
    ref = sp.solve(m, gpu=gpu, conv_tol_grad=5.e-10)
    axis = np.array([0., 0., 1.])
    origin = m.atom_coords()[0]
    z = np.array([0., .13, .75, 1.5, 2.3])
    p = sd.project(ref, z, axis=axis, origin=origin)
    dhf = scf.dhf.DHF(m)
    dhf.check_linear_dependency = full_rkb
    dhf.direct_scf_tol = 1.e-14
    dhf.with_ssss = True
    dhf.with_gaunt = dhf.with_breit = False
    dhf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    if not dhf.converged:
        raise RuntimeError(f'physical DHF failed for {label}')
    # PySCF scales each small basis function by 1/(2c).
    k = m.nao_2c()
    d = dhf.make_rdm1()
    d[k:, k:] /= (2.*lib.param.LIGHT_SPEED)**2
    large, small = integrate(m, d[None], z, axis, origin, order)
    return dict(label=label, gpu=gpu, order=order, energy=ref.e_tot-dhf.e_tot,
                count=float(p.total.electrons), population=float(p.small.electrons),
                large=maxabs(p.large.density-large), small=maxabs(p.small.density-small),
                plane=maxabs(p.total.density-large-small),
                core=float(p.total.density[0]), core_small=float(p.small.density[0]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--planes', action='store_true')
    group.add_argument('--dhf', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--order', type=int, default=22)
    args = parser.parse_args()
    if args.planes or args.dhf:
        for name in REAL if args.dhf else ('HeH', 'LiH', 'water', 'H2+'):
            print(json.dumps((dhf if args.dhf else planes)(name, args.order, args.gpu)),
                  flush=True)
    else:
        for name in LABELS:
            print(json.dumps(fields(name, gpu=args.gpu)), flush=True)
