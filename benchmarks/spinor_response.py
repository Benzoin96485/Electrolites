"""Independent spherical-spinor RPA, finite fields and LiH dispersion."""
import argparse
import json

import numpy as np
import scipy.linalg as la
from pyscf import gto

from electrolites import x2c_spinor as sp
from electrolites._population import host
from .spinor_london import _one, _eri


def molecule(label):
    if label == 'LiH':
        return gto.M(atom='Li .1 -.2 .3; H .43 .08 1.86', basis='sto-3g', verbose=0)
    if label == 'HeH':
        return gto.M(atom='He .1 -.2 .3; H .43 .08 .91', basis='6-31g',
                     charge=1, verbose=0)
    if label == 'water':
        return gto.M(atom='O 0 0 0; H .1 .8 .54; H -.2 -.72 .58',
                     basis='sto-3g', verbose=0)
    if label == 'H':
        return gto.M(atom='H .1 -.2 .3', basis='6-31g**', spin=1, verbose=0)
    raise ValueError(label)


def _operators(state):
    m, c = state.mol, state._system.c
    if m.cart or m.nao > 10:
        raise ValueError('small spherical test molecule required')
    s, h, _, _ = _one(m, c, False, False)
    t = np.vstack(m.sph2spinor_coeff())
    u = la.block_diag(t, t)
    d = u.conj().T @ host(state.rkb_density) @ u
    with m.with_common_orig(state._system.origin):
        r = np.stack([la.block_diag(a, b) for a, b in zip(
            m.intor('int1e_r_spinor'), m.intor('int1e_sprsp_spinor'), strict=True)])
    return u, d, s, h+np.einsum('a,aij->ij', state._system.field, r), r


def explicit(state, z, negative=True, operators=None):
    """Use unscaled complex AO ERIs and the two independent RPA blocks."""
    m = state.mol
    u, d, s, h, r = _operators(state)
    if operators is not None:
        r = operators
    g, _ = _eri(m, False, False)
    f = h+np.einsum('ijkl,lk->ij', g, d)-np.einsum('ijkl,jk->il', g, d)
    chol = la.cholesky(s, lower=True)
    _, p = la.eigh(chol.conj().T @ d @ chol)
    p = la.solve_triangular(chol.conj().T, p)
    k = m.nelectron

    def orbitals(t):
        e, v = la.eigh(t.conj().T@f@t)
        return e, t@v

    ei, o = orbitals(p[:, -k:])
    ea, v = orbitals(p[:, :-k])
    if not negative:
        ea, v = ea[2*m.nao:], v[:, 2*m.nao:]
    a = np.einsum('pqrs,pa,qi,rj,sb->aibj', g, v.conj(), o, o.conj(), v, optimize=True)
    a -= np.einsum('pqrs,pa,qb,rj,si->aibj', g, v.conj(), v, o.conj(), o, optimize=True)
    b = np.einsum('pqrs,pa,qi,rb,sj->aibj', g, v.conj(), o, v.conj(), o, optimize=True)
    b -= b.swapaxes(1, 3).copy()
    delta = (ea[:, None]-ei).ravel()
    n = len(delta)
    a = a.reshape(n, n)+np.diag(delta)
    b = b.reshape(n, n)
    mat = np.block([[a-z*np.eye(n), b], [b.conj(), a.conj()+z*np.eye(n)]])
    q = (v.conj().T @ r @ o).reshape(len(r), n).T
    xy = la.solve(mat, -np.vstack([q, q.conj()]))
    x, y = xy.T.reshape(len(r), 2, -1, k).swapaxes(0, 1)
    dd = v @ x @ o.conj().T + o @ y.swapaxes(1, 2) @ v.conj().T
    return -np.einsum('aij,bji->ab', r, dd), u @ dd @ u.conj().T


def single(state, z):
    """One electron: all Coulomb and exchange terms cancel in the response."""
    _, d, s, h, r = _operators(state)
    e, p = la.eigh(h, s)
    e0 = np.einsum('ij,ji', h, d).real
    mask = abs(e-e0) > 1.e-8
    v, gap = p[:, mask], e[mask]-e0
    strength = np.einsum('ij,ajk,km,lm,bli->abm', d, r, v, v.conj(), r, optimize=True)
    return (strength/(gap-z)+strength.swapaxes(0, 1)/(gap+z)).sum(axis=2)


def finite(state, direction, step=.0002):
    """Richardson differentiation of the fully relaxed density and dipole."""
    sys = state._system

    def value(t):
        s = sp.solve(state.mol, origin=sys.origin, field=sys.field+t*direction,
                     dm0=host(state.density), paired=state.paired, gpu=state.backend == 'gpu',
                     light_speed=sys.c, conv_tol_grad=1.e-11, conv_tol=1.e-13)
        return s.dipole(), host(s.rkb_density)

    return tuple((-a+8*b-8*c+d)/(12*step) for a, b, c, d in
                 zip(*(value(i*step) for i in (2, 1, -1, -2)), strict=True))


def check(label, *, gpu=False, negative=True, speed=12.):
    z = .13+.007j
    state = sp.solve(molecule(label), gpu=gpu, light_speed=speed,
                     field=(.002, -.001, .003), origin=(.4, .1, -.2),
                     conv_tol=1.e-13, conv_tol_grad=1.e-11)
    row = state.response(z.real, damping=z.imag, density=True, negative=negative)
    alpha, dd = explicit(state, z, negative)
    errors = dict(alpha=float(np.max(abs(host(row.alpha)-alpha))),
                  density=float(np.max(abs(host(row.rkb_density)-dd))), residual=row.residual)
    if negative:
        if state.mol.nelectron == 1:
            errors['one'] = float(np.max(abs(single(state, z)-host(row.alpha))))
        else:
            direction = np.array([.24, -.67, .31])
            da, dm = finite(state, direction)
            st = state.response(density=True)
            errors['field'] = float(np.max(abs(host(st.alpha)@direction-da)))
            errors['field_dm'] = float(np.max(abs(np.einsum(
                'a,aij->ij', direction, host(st.rkb_density))-dm)))
    return errors


def dispersion(gpu=False):
    """LiH, matching the geometry and linewidth in the DIRAC tutorial."""
    mol = gto.M(atom='Li 0 0 -.398725; H 0 0 1.196175', basis='aug-cc-pvdz', verbose=0)
    state = sp.solve(mol, gpu=gpu, conv_tol_grad=2.e-10)
    freq = np.linspace(.13, .16, 16)
    r = state.response(freq, damping=.005, negative=False)
    alpha = host(r.alpha)[:, 2, 2]
    peak = freq[np.argmax(alpha.imag)]
    return dict(nao=mol.nao, e_tot=state.e_tot, max_residual=float(max(r.residual)),
                peak=float(peak), frequencies=freq.tolist(),
                real=alpha.real.tolist(), imaginary=alpha.imag.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--dispersion', action='store_true')
    args = parser.parse_args()
    for label in ('H', 'HeH', 'LiH', 'water'):
        for negative in (True, False):
            print(label, negative, json.dumps(check(label, gpu=args.gpu, negative=negative)))
    if args.dispersion:
        print(json.dumps(dispersion(args.gpu)))
