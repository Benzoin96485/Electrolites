"""Re-optimize high-spin common orbitals at each nuclear or field perturbation.

Example: python -m benchmarks.oomp2_rohf_response --gpu --fit
"""
import argparse
import json

import numpy as np
from pyscf import gto, scf

from electrolites.oomp2 import MP2, OOMP2, host
from .regmp2_rohf import SYSTEMS
from .oomp2 import SCS

BOHR = .5291772083  # angstrom, to match the native geometries
AUX = 'def2-svp-ri'
JK = 'def2-universal-jkfit'
GEOMETRY = dict(SYSTEMS, hh=('H 0 .1 0; H .05 .1 1.5', 2),
                ch2=('C .04 0 0; H .03 1.01 .42; H .1 -1.02 .45', 2))
OPTIONS = dict(bare={}, scs=SCS, sos=dict(c_os=1.3, c_ss=0.),
               kappa=dict(kappa=1.45), sigma=dict(sigma=.9), sigma2=dict(sigma2=.9),
               small=dict(kappa=.0001), large=dict(kappa=100.),
               scaled=dict(kappa=.81, **SCS))


def molecule(name):
    xyz, spin = GEOMETRY[name]
    return gto.M(atom=xyz, spin=spin, basis='def2-svp', unit=BOHR, verbose=0)


def polish(mf):
    """Remove residual ROHF energy noise before differentiating fixed orbitals."""
    from scipy.linalg import expm
    from scipy.optimize import root

    ref = mf.to_cpu() if hasattr(mf.mo_coeff, 'get') else mf
    c, occ = host(mf.mo_coeff), host(mf.mo_occ)
    h = host(mf.get_hcore())
    idx = np.where(occ[:, None] < occ[None, :])

    def rotate(z):
        k = np.zeros((len(occ), len(occ)))
        k[idx] = z
        return c @ expm(k-k.T)

    def residual(z):
        u = rotate(z)
        f = h + ref.get_veff(ref.mol, ref.make_rdm1(u, occ))
        return ref.get_grad(u, occ, f)

    x = np.zeros(len(idx[0]))
    if x.size and abs(residual(x)).max() > 5.e-13:
        sol = root(residual, x, method='krylov', options={'fatol': 5.e-13, 'maxiter': 20})
        if abs(sol.fun).max() > 5.e-12:
            raise RuntimeError('ROHF residual after refinement')
        if ref is mf:
            mf.mo_coeff = rotate(sol.x)
        else:
            import cupy
            mf.mo_coeff = cupy.asarray(rotate(sol.x))
    return mf


def reference(mol, fit=False, gpu=False, perturbation=None, dm=None, *, refine=False):
    mf = scf.rohf.ROHF(mol)
    if fit:
        mf = mf.density_fit(auxbasis=JK)
    if gpu:
        mf = mf.to_gpu()
    oxygen = mol.nelectron == 16 and mol.spin == 2
    if oxygen and gpu and perturbation is not None:
        # Start a perturbed GPU solve at a tightly stationary determinant
        # on this branch. Re-evaluate J/K and convergence on the device.
        seed = reference(mol, fit, False, perturbation, host(dm) if dm is not None else None)
        dm = seed.make_rdm1()
    if perturbation is not None:
        h = mf.get_hcore()
        if gpu:
            import cupy
            perturbation = cupy.asarray(perturbation)
        h = h + perturbation
        mf.get_hcore = lambda *args: h
    mf.direct_scf_tol = 1.e-14
    # StreamObject.run passes only positional arguments to the SCF kernel.
    mf.run(dm, conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=160)
    if not mf.converged and oxygen:
        first = polish(mf)
        mf.kernel(dm0=first.make_rdm1())
    if not mf.converged:
        raise RuntimeError('ROHF did not converge')
    if oxygen or refine:
        return polish(mf)
    return mf


def solve(mf, kind='bare', frozen=0, fixed=False):
    options = dict(auxbasis=AUX, frozen=frozen, **OPTIONS[kind])
    if fixed:
        return MP2(mf, rohf_singles=False, **options).run()
    m = OOMP2(mf, **options)
    m.conv_tol_grad = 1.e-9
    m.kernel()
    if not m.converged:
        raise RuntimeError(f'orbital residual {m.grad_norm:.3g}')
    return m


def slope(values, h):
    a, b, c, d = values
    return ((a-d)+8*(c-b))/(12*h)


def finite(name, kinds, *, frozen=0, fixed=False, fit=False, gpu=False, full=False):
    mol = molecule(name)
    mf = reference(mol, fit, gpu, refine=fixed)
    base = [solve(mf, kind, frozen, fixed) for kind in kinds]
    dm = mf.make_rdm1()
    rng = np.random.default_rng(102)
    xyz = mol.atom_coords()
    move = rng.normal(size=xyz.shape)
    move /= np.linalg.norm(move)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    field = mol.intor_symmetric('int1e_r', comp=3)
    rand = rng.normal(size=(mol.nao, mol.nao))
    rand = (rand+rand.T)/np.linalg.norm(rand+rand.T)
    moves = np.eye(xyz.size).reshape(-1, *xyz.shape) if full else [move]
    axes = np.eye(3) if full else [axis]
    out = [{} for _ in kinds]

    def probe(label, predicted, fn, step):
        values = []
        for h in (-2*step, -step, step, 2*step):
            m = fn(h)
            values.append(np.array([solve(m, k, frozen, fixed).e_tot for k in kinds]))
        errors = abs(predicted-slope(values, step))
        for rec, err in zip(out, errors):
            rec[label] = max(rec.get(label, 0.), float(err))

    gradients = np.array([x.gradient() for x in base])
    for u in moves:
        probe('nuclear', np.einsum('xij,ij->x', gradients, u),
              lambda h: reference(mol.set_geom_(xyz+h*u, unit='Bohr', inplace=False),
                                  fit, gpu, dm=dm, refine=fixed), .002)
    dip = np.array([x.dipole('AU') for x in base])
    for u in axes:
        op = np.einsum('x,xij->ij', u, field)
        probe('dipole', (mol.atom_charges() @ xyz-dip) @ u,
              lambda h: reference(mol, fit, gpu, h*op, dm, refine=fixed), .0004)
    den = np.array([host(x.make_rdm1()) for x in base])
    # The ROHF orbital response of triplet O2 has large higher derivatives
    # along this probe. Check the local slope below the field scale used
    # for dipoles. Tightening the SCF alone cannot remove truncation error.
    probe('density', np.einsum('xsij,ij->x', den, rand),
          lambda h: reference(mol, fit, gpu, h*rand, dm, refine=fixed), .0001 if name == 'o2' else .0004)
    for i, (k, r, m) in enumerate(zip(kinds, out, base)):
        r['trace'] = float(abs(np.einsum('sij,ij->s', den[i], mol.intor('int1e_ovlp'))
                               -mol.nelec).max())
        r['translation'] = float(abs(gradients[i].sum(axis=0)).max())
        if not fixed:
            r['gradient'] = m.grad_norm
        print(name, k, frozen, fixed, fit, gpu, m.e_tot, json.dumps(r), flush=True)
        if not all(v < 2.e-7 for v in r.values()):
            raise AssertionError(r)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', nargs='+', choices=GEOMETRY, default=['nh2', 'o2', 'h3'])
    p.add_argument('--methods', nargs='+', choices=OPTIONS, default=list(OPTIONS))
    p.add_argument('--fit', action='store_true')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--core', action='store_true')
    p.add_argument('--fixed', action='store_true')
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    for case in args.cases:
        nf = (2 if case == 'o2' else 1) if args.core else 0
        finite(case, args.methods, frozen=nf, fixed=args.fixed, fit=args.fit,
               gpu=args.gpu, full=args.full)
