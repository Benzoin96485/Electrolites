"""Nuclear Hessians versus displaced forces and independent four-spinor DHF."""
import argparse
import json
import time
from dataclasses import replace

import numpy as np
import scipy.linalg as la
from pyscf import gto, lib, scf

from electrolites import spinor_raman as raman, vibrations
from electrolites import x2c_spinor as sp
from electrolites._population import host
from .spinor_raman import maximum, system
from .x2c_spinor import full_rkb


def molecule(label):
    if label == 'H2+':
        return gto.M(atom='H 0 0 0; H .3 -.2 1.08', charge=1, spin=1,
                     basis='6-31g', verbose=0)
    return system(label)


def _diff(f, step):
    return tuple((-a+8*b-8*c+d)/(12*step) for a, b, c, d in
                 zip(*(f(i*step) for i in (2, 1, -1, -2)), strict=True))


def check(label, gpu=False, speed=12., step=.00065):
    """Probe the explicit and relaxed parts along the same direction."""
    m = molecule(label)
    options = dict(light_speed=speed, field=(.003, .002, -.001), origin=(.2, -.2, .4),
                   gpu=gpu, conv_tol=1.e-13, conv_tol_grad=5.e-12 if speed else 5.e-10)
    ref = sp.solve(m, **options)
    start = time.perf_counter()
    h = ref.hessian(components=True)
    seconds = time.perf_counter()-start
    v = np.random.default_rng(17).normal(size=(m.natm, 3))
    v /= np.linalg.norm(v)

    def moved(t):
        q = m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False)
        s = sp.solve(q, dm0=host(ref.density), **options)
        # Keep raw D and W fixed, displace the integral centers only.
        fixed = replace(ref, _system=s._system)
        g = fixed.gradient(components=True, translation=False)
        return (g.one, g.interaction, g.pulay, s.gradient(translation=False),
                host(s.rkb_density), s.dipole())

    one, two, metric, grad, dd, dmu = _diff(moved, step)

    def error(a, value):
        return maximum(np.einsum('abxy,by->ax', a, v)-value)

    r = h.response
    row = dict(label=label, seconds=seconds, one=error(h.one, one),
               interaction=error(h.interaction, two), metric=error(h.metric, metric),
               total=error(h.total, grad), symmetry=h.asymmetry, residual=r.residual,
               translation=maximum(h.total.sum(axis=0)), idempotency=r.idempotency_error,
               dipole=maximum(dmu-np.einsum('axk,ax->k', r.dipole, v)),
               reciprocal=maximum(r.dipole-ref.raman().dipole))
    if ref.paired:
        row['density'] = maximum(dd-np.einsum('axij,ax->ij', host(r.rkb_density), v))
    return row


def dhf(label='water', gpu=False, step=.001):
    """Full spherical-spinor DHF in PySCF with all metric directions retained."""
    mol = molecule(label)
    if mol.cart:
        raise ValueError('spherical basis required')
    ref = sp.solve(mol, gpu=gpu, conv_tol_grad=2.e-10, conv_tol=1.e-13)
    h = ref.hessian()
    v = np.random.default_rng(171).normal(size=(mol.natm, 3))
    v /= np.linalg.norm(v)
    t = np.vstack(mol.sph2spinor_coeff())
    u = la.block_diag(t, 2.*lib.param.LIGHT_SPEED*t)
    d0 = u.conj().T@host(ref.rkb_density)@u
    norms = []

    def gradient(step):
        m = mol.set_geom_(mol.atom_coords()+step*v, unit='Bohr', inplace=False)
        mf = scf.dhf.DHF(m)
        mf.with_gaunt = mf.with_breit = False
        mf.with_ssss = True
        mf.check_linear_dependency = full_rkb
        mf.direct_scf_tol = 1.e-14
        mf.run(d0, conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=100)
        if not mf.converged:
            raise RuntimeError('DHF did not converge')
        norms.append(float(la.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ))))
        return (mf.nuc_grad_method().kernel(),)

    got, = _diff(gradient, step)
    return dict(label=label, step=step, orbital_gradient=max(norms),
                error=maximum(got-np.einsum('abxy,by->ax', h, v)))


def nonrelativistic(gpu=False):
    m = molecule('HeH')
    mf = scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-11)
    target = mf.Hessian().kernel()
    errors = []
    for c in (40., 80., 160.):
        ref = sp.solve(m, light_speed=c, gpu=gpu, conv_tol_grad=1.e-10)
        errors.append(maximum(ref.hessian()-target))
    return errors


def spectrum(label='LiH', gpu=False, probe=.074+.006j):
    """IR and Raman at the given geometry, without optimizing coordinates."""
    m = molecule(label)
    ref = sp.solve(m, gpu=gpu, conv_tol_grad=5.e-10)
    h = ref.hessian(components=True)
    ir = vibrations.ir_modes(m, h.total, h.response.dipole)
    r = ref.raman(probe.real, damping=probe.imag)
    ra = raman.activities(m, h.total, r.polarizability)
    return dict(label=label, probe=[probe.real, probe.imag], energy=ref.e_tot,
                force=maximum(ref.gradient()),
                frequency=ir['all_frequencies'].tolist(), ir=ir['ir_intensity'].tolist(),
                raman=ra['activity'].tolist(), reciprocal=maximum(r.dipole-h.response.dipole))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--physical', action='store_true')
    p.add_argument('--dhf', action='store_true')
    p.add_argument('--label', nargs='+', default=['HeH', 'H2+', 'LiH', 'water', 'cart'])
    args = p.parse_args()
    for label in args.label:
        print(json.dumps(check(label, args.gpu, None if args.physical else 12.)))
        if args.dhf and label != 'cart':
            print(json.dumps(dhf(label, args.gpu)))
        if args.physical:
            # The optical Raman source can drive a Kramers zero mode.
            probe = 0j if molecule(label).spin else .074+.006j
            print(json.dumps(spectrum(label, args.gpu, probe=probe)))
    print('RHF limit', nonrelativistic(args.gpu))
