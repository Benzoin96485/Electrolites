"""Independent magnetic spherical-spinor RPA and relaxed field checks."""
import argparse
import json

import numpy as np

from electrolites import x2c_spinor as sp
from electrolites._population import host
from .spinor_magnetism import _spherical
from .spinor_response import explicit, molecule


def _vertices(state, result):
    m = state.mol
    zeta = np.zeros(m.natm)
    zeta[list(result.atoms)] = result.zeta
    _, _, b, n = _spherical(m, state._system.c, result.origin, zeta)
    return np.concatenate([b, *n[list(result.atoms)]])


def rpa(state, result):
    """Both RPA blocks and unscaled spinor integrals in spherical AOs."""
    r = result.response
    v = _vertices(state, result)
    return explicit(state, r.frequency+1j*r.damping, r.negative, v)


def finite(state, result, direction, step=.002):
    """Re-converge the complex, unpaired SCF with displaced magnetic fields."""
    sys = state._system
    op = _vertices(state, result)
    t = np.vstack(state.mol.sph2spinor_coeff())
    z = np.zeros_like(t)
    u = np.block([[t, z], [z, t]])
    op = u @ op @ u.conj().T
    dh = sys.xp.asarray(np.einsum('a,aij->ij', direction, op))

    def point(j):
        y = sp._kernel(sys, False, state.density, 1.e-13, 2.e-11, 100, j*step*dh)
        d = host(y.rkb_density)
        return y.e_tot, d

    data = [point(j) for j in (-2, -1, 1, 2)]
    e = np.array([a-state.e_tot for a, _ in data])
    d = np.stack([b for _, b in data])
    dd = np.einsum('n,nij->ij', [1., -8., 8., -1.], d)/(12*step)
    chi = np.array([1., -16., -16., 1.]) @ e/(12*step**2)
    return chi, -np.einsum('aij,ji->a', op, dd), dd


def check(label, *, speed=12., gpu=False, negative=True, exponent='charge', displacement=True):
    state = sp.solve(molecule(label), gpu=gpu, light_speed=speed,
                     field=(.002, -.001, .003), origin=(.4, .1, -.2),
                     conv_tol=1.e-13, conv_tol_grad=1.e-11)
    kw = dict(density=True, negative=negative, origin=(.1, -.24, .63),
              magnetization=exponent)
    x = state.magnetic_response(.13, damping=.007, **kw)
    a, d = rpa(state, x)
    r = x.response
    out = dict(label=label, speed=speed, gpu=gpu, negative=negative, exponent=exponent,
               alpha=float(np.max(abs(host(r.alpha)-a))),
               density=float(np.max(abs(host(r.rkb_density)-d))), residual=r.residual)
    if state.paired:
        static = state.magnetic_response(**kw)
        out['chi'] = float(static.isotropic.real)
        out['ppm'] = host(static.isotropic_ppm).real.tolist()
        a, d = rpa(state, static)
        r = static.response
        out['static'] = float(np.max(abs(host(r.alpha)-a)))
        out['static_dm'] = float(np.max(abs(host(r.rkb_density)-d)))
        if negative and displacement:
            for j, key in enumerate(['field', 'nuclear', 'both']):
                v = np.random.default_rng(16+j).normal(size=len(a))
                if j == 0:
                    v[3:] = 0.
                elif j == 1:
                    v[:3] = 0.
                v /= np.linalg.norm(v)
                chi, slope, dm = finite(state, static, v)
                out[key+'_curvature'] = float(abs(v@a@v-chi))
                out[key] = float(np.max(abs(a@v-slope)))
                out[key+'_dm'] = float(np.max(abs(np.einsum('a,aij->ij', v, d)-dm)))
    return out


def pyscf_reference(label, *, gpu=False):
    """Two CPHF scales in a separate DHF ground state, fixed common gauge."""
    from pyscf import gto, scf
    from pyscf.data import nist
    from pyscf.prop.nmr import dhf

    m = (gto.M(atom='H 0 0 0; H .13 -.07 .72', basis='6-31g**', verbose=0)
         if label == 'H2' else molecule(label))
    if m.spin:
        raise ValueError('closed shell required')
    state = sp.solve(m, conv_tol=1.e-13, conv_tol_grad=1.e-10, gpu=gpu)
    x = state.magnetic_response(origin=(.13, .2, -.15))
    mf = scf.DHF(m.copy())
    mf.conv_tol, mf.conv_tol_grad = 1.e-13, 1.e-9
    mf.direct_scf_tol = 1.e-15
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError('DHF did not converge')
    n = dhf.NMR(mf)
    n.mb, n.gauge_orig = 'RKB', x.origin
    n.conv_tol, n.max_cycle_cphf = 1.e-12, 120
    c, i, e = mf.mo_coeff, mf.mo_occ > 0, mf.mo_energy
    h = c.conj().T @ n.get_fock(mf.make_rdm1()) @ c[:, i]
    vind = dhf.gen_vind(mf, c, mf.mo_occ)
    out = dict(label=label, gpu=gpu, energy=state.e_tot-mf.e_tot,
               c_alpha=nist.ALPHA*x.speed, ppm=host(x.isotropic_ppm).real.tolist())
    for factor in (1, 10000, 1000000):
        mo = n.solve_mo1(h1=h*factor)[0]/factor
        res = mo*(e[:, None]-e[i])+h+vind(mo).reshape(mo.shape)
        val = n.shielding(mo1=mo)/(nist.ALPHA*x.speed)**2
        out[str(factor)] = dict(residual=float(np.max(abs(res[:, ~i]))),
                                error_ppm=float(np.max(abs(val-host(x.ppm)))))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', default='HeH', choices=['H', 'HeH', 'LiH', 'water', 'H2'])
    p.add_argument('--speed', type=float, default=12.)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--positive', action='store_true')
    p.add_argument('--gaussian', action='store_true')
    p.add_argument('--pyscf', action='store_true')
    args = p.parse_args()
    if args.pyscf:
        print(json.dumps(pyscf_reference(args.label, gpu=args.gpu)))
    elif args.label == 'H2':
        p.error('H2 is for --pyscf')
    else:
        print(json.dumps(check(args.label, speed=args.speed, gpu=args.gpu, negative=not args.positive,
                               exponent=4.7 if args.gaussian else 'charge')))
