"""Directional checks of spinor nuclear field gradients and contact slopes."""
import argparse
import json

import numpy as np
from pyscf import gto
import scipy.linalg as la

from electrolites import x2c_spinor
from electrolites._population import host
from .spinor_hessian import _diff, molecule
from .spinor_raman import maximum


def _independent(state, atom, step=.002):
    """Probe a displaced spherical spinor potential, bypassing Pauli ERI code."""
    m = state.mol
    if m.cart:
        raise ValueError('spherical functions required')
    u = np.vstack(m.sph2spinor_coeff())
    w = la.block_diag(u, u)
    d = w.conj().T@host(state.rkb_density)@w
    pos = m.atom_coord(atom)
    z = m._env[m._atm[atom, gto.PTR_ZETA]]

    def force(delta):
        with m.with_rinv_origin(pos+delta), m.with_rinv_zeta(z):
            ll = m.intor('int1e_iprinv_spinor')
            ss = m.intor('int1e_ipsprinvsp_spinor')
        n = len(d)//2
        return 2*(np.einsum('xij,ji->x', ll, d[:n, :n])
                  + np.einsum('xij,ji->x', ss, d[n:, n:])).real

    def estimate(h):
        return np.stack([(force(e)-force(-e))/(2*h) for e in h*np.eye(3)])

    q = (64*estimate(step/2)-20*estimate(step)+estimate(2*step))/45
    # For point nuclei evaluate the density independently with the small
    # spinor amplitudes at the probe, without a numerical Laplacian.
    rho = -q.trace()/(4*np.pi)
    if not z:
        a = m.eval_gto('GTOval_spinor', pos[None])[:, 0]
        b = m.eval_gto('GTOval_sp_spinor', pos[None])[:, 0]
        f = la.block_diag(a, b)
        rho = np.trace(f@d@f.conj().T).real
    return np.eye(3)*q.trace()/3-q, rho


def check(label='water', gpu=False, speed=12., step=.0008, probe=False):
    m = molecule(label)
    opt = dict(gpu=gpu, field=(.003, -.002, .001), origin=(.3, -.2, .1), light_speed=speed,
               conv_tol=1.e-13, conv_tol_grad=1.e-11 if speed else 4.e-10)
    ref = x2c_spinor.solve(m, **opt)
    v = np.random.default_rng(73).normal(size=(m.natm, 3))
    v /= np.linalg.norm(v)
    grad = ref.efg_grad()
    sub = ref.efg_grad(directions=v)
    select = [(i, k) for i, row in enumerate(grad)
              for k in ('V', 'V_el', 'rho0', 'eta', 'C_Q_MHz', 'principal')
              if row['d'+k] is not None]

    def displaced(h):
        mol = m.set_geom_(m.atom_coords()+v*h, unit='Bohr', inplace=False)
        s = x2c_spinor.solve(mol, **opt)
        obs = s.efg()
        values = tuple(obs[i][k] for i, k in select)
        if probe:
            return (*values, *_independent(s, 0))
        return values

    values = _diff(displaced, step)
    result = dict(label=label, c=ref._system.c, gpu=gpu, step=step,
                  residual=grad[0]['response_residual'])
    for j, (i, k) in enumerate(select):
        target = grad[i]['d'+k]
        exact = np.einsum('ac,ac...->...', v, target)
        for key, err in [(k, maximum(exact-values[j])),
                         ('translation', maximum(target.sum(axis=0))),
                         ('projection', maximum(exact-sub[i]['d'+k][0]))]:
            result[key] = max(err, result.get(key, 0.))
    if probe:
        result['probe'] = maximum(sub[0]['dV_el'][0]-values[-2])
        result['spinor_density'] = maximum(sub[0]['drho0'][0]-values[-1])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', nargs='+', default=['water', 'cart', 'HeH', 'LiH', 'H2+'])
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--physical', action='store_true')
    p.add_argument('--probe', action='store_true')
    args = p.parse_args()
    for name in args.label:
        print(json.dumps(check(name, args.gpu, None if args.physical else 12.,
                               probe=args.probe and name != 'cart')))
