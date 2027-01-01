"""Independent spinor-current matrices, signed spectra and explicit RPA."""
import argparse
import json

import numpy as np
import scipy.linalg as la

from electrolites import spinor_velocity as sv, x2c_spinor as sp
from electrolites._population import host
from .spinor_london import _eri
from .spinor_response import _operators, explicit, molecule
from .spinor_raman import maximum


def operators(state):
    """Recover c alpha from the origin derivative of the Zeeman operator."""
    mol, c = state.mol, state._system.c
    ans = []
    for i in range(3):
        # Shift O along j. d [ (r-O) cross sigma ]_k / d O_j = sigma_i
        # for cyclic i,j,k. The LS magnetic matrix carries a factor 1/2.
        unit = np.eye(3)[(i+1) % 3]
        with mol.with_common_orig(unit):
            a = mol.intor('int1e_cg_sa10sp_spinor')
        with mol.with_common_orig(-unit):
            a -= mol.intor('int1e_cg_sa10sp_spinor')
        ls = c*a[(i+2) % 3]
        zero = np.zeros_like(ls)
        ans.append(np.block([[zero, ls], [ls.conj().T, zero]]))
    return np.stack(ans)


def single(state, z, negative, *, bare=False):
    """Resolve signed denominators for a hydrogenic reference with a dark partner."""
    _, d, s, h, r = _operators(state)
    e0 = np.einsum('ij,ji', h, d).real
    if not negative and not bare:
        # The Fock projector on the reference virtuals need not be
        # invariant under the bare one-electron Hamiltonian.
        g, _ = _eri(state.mol, False, False)
        f = h + np.einsum('ijkl,lk->ij', g, d) - np.einsum('ijkl,jk->il', g, d)
        v = la.eigh(f, s)[1][:, len(s)//2+1:]
        e, p = la.eigh(v.conj().T@h@v)
        p = v@p
    else:
        e, p = la.eigh(h, s)
    mask = abs(e-e0) > 1.e-8
    if not negative and bare:
        mask[:len(mask)//2] = False
    v, gap = p[:, mask], e[mask]-e0
    a = np.concatenate((r, operators(state)))
    strength = np.einsum('ij,ajk,km,lm,bli->abm', d, a, v, v.conj(), a, optimize=True)
    full = (strength/(gap-z)+strength.swapaxes(0, 1)/(gap+z)).sum(axis=2)
    vp = strength[3:, 3:]
    regular = ((vp/(gap-z)+vp.swapaxes(0, 1)/(gap+z))/gap**2).sum(axis=2)
    mixed = strength[:3, 3:]
    mx = ((mixed/(gap-z)-strength[3:, :3].swapaxes(0, 1)/(gap+z))/(1j*gap)).sum(axis=2)
    return full, regular, mx


def check(label, *, speed=12., gpu=False, negative=True, omega=.13, damping=.007):
    m = molecule(label)
    state = sp.solve(m, gpu=gpu, light_speed=speed, conv_tol=1.e-13,
                     conv_tol_grad=1.e-11 if speed else 5.e-10,
                     field=np.zeros(3) if label == 'H' else (.002, -.001, .003),
                     origin=(.4, .1, -.2))
    z = complex(omega, damping)
    u, _, _, _, r = _operators(state)
    v = operators(state)
    t = host(state._system.ao)
    raw = host(sv._dirac(state._system))
    static = state.velocity(omega, damping=damping, negative=negative, density=True)
    k = np.block([[host(static.dipole_dipole), host(static.dipole_current)],
                  [host(static.current_dipole), host(static.velocity)]])
    ref, dm = explicit(state, z, negative, np.concatenate((r, v)))
    mod, lv = host(static.modified_velocity), host(static.length_velocity)
    k0, slope = host(static.velocity_static), host(static.velocity_slope)
    mixed = host(static.mixed_static)
    row = dict(name=label, c=state._system.c, gpu=gpu, negative=negative,
               current=maximum(t.T@u@v@u.conj().T@t-raw), joint=maximum(k-ref),
               density=maximum(host(static.rkb_density)-dm[3:]),
               residual=static.residual, static=static.static_residual,
               identity=maximum(k[3:, 3:]-k0-1j*z*slope-z*z*mod),
               cross=maximum(k[:3, 3:]-mixed-1j*z*lv),
               reverse=maximum(k[3:, :3]-mixed.T+1j*z*host(static.velocity_length)),
               norm=maximum(k0), regular=maximum(mod), linear=maximum(slope))
    if label == 'H':
        full, regular, mx = single(state, z, negative)
        row.update(single=maximum(k-full), modified=maximum(mod-regular), mixed=maximum(lv-mx))
        if not negative:
            row['bare_projector'] = maximum(k-single(state, z, negative, bare=True)[0])
    return row


def spin_operators(m):
    """Use (sigma.p) sigma_i (sigma.p) = 2 p_i sigma.p - sigma_i p^2."""
    sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    pp = -m.intor('int1e_ipipovlp').reshape(3, 3, m.nao, m.nao)
    large = np.stack([np.kron(a, m.intor('int1e_ovlp')) for a in sigma])
    small = 2*np.einsum('xab,yxij->yaibj', sigma, pp).reshape(large.shape)
    small -= np.stack([np.kron(a, 2*m.intor('int1e_kin')) for a in sigma])
    return .5*np.stack([la.block_diag(a, b) for a, b in zip(large, small, strict=True)])


def locked(*, speed=12., gpu=False, negative=True):
    """Constrain explicit unsymmetrized RPA using a Schur complement."""
    from pyscf import gto
    m = gto.M(atom='N 0 0 0; H .1 .8 .54; H -.2 -.72 .58',
              basis='sto-3g', spin=1, verbose=0)
    s = sp.solve(m, gpu=gpu, light_speed=speed, conv_tol=1.e-13, conv_tol_grad=5.e-10)
    z = .13+.007j
    kw = dict(damping=z.imag, fixed_axis=True, negative=negative, density=True)
    y = s.velocity(z.real, **kw)
    u, d, _, _, r = _operators(s)
    v = operators(s)
    spin = u.conj().T @ spin_operators(m) @ u
    axis = np.einsum('ij,aji->a', d, spin).real
    axis /= la.norm(axis)
    b = np.einsum('ai,ajk->ijk', la.null_space(axis[None]), spin)
    ops = np.concatenate((r, v, b))
    a, dm = explicit(s, z, negative, ops)
    c = la.solve(a[6:, 6:], a[6:, :6])
    k = a[:6, :6]-a[:6, 6:]@c
    dx = dm[:6]-np.einsum('ia,ijk->ajk', c, dm[6:])
    out = np.block([[host(y.dipole_dipole), host(y.dipole_current)],
                    [host(y.current_dipole), host(y.velocity)]])
    length = s.response(z.real, **kw)
    comm = s.velocity(z.real, current='commutator', **kw)
    joint = s.multipole(z.real, **kw)
    return dict(c=s._system.c, gpu=gpu, negative=negative, axis=maximum(y.spin_axis-axis),
                raw=maximum(out-k), density=maximum(host(y.rkb_density)-dx[3:]),
                length=maximum(host(length.rkb_density)-dx[:3]),
                mixed=maximum(host(joint.dipole_dipole)-k[:3, :3]),
                comm=maximum(host(comm.modified_velocity)-host(length.alpha)),
                regular=maximum(host(y.modified_velocity)
                                -(k[3:, 3:]-host(y.velocity_static)
                                  -1j*z*host(y.velocity_slope))/z**2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', nargs='+', default=['HeH', 'LiH', 'water', 'H'])
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--physical', action='store_true')
    p.add_argument('--fixed-axis', action='store_true')
    args = p.parse_args()
    if args.fixed_axis:
        for neg in (True, False):
            print(json.dumps(locked(speed=None if args.physical else 12.,
                                    gpu=args.gpu, negative=neg)), flush=True)
        raise SystemExit
    for name in args.label:
        for neg in (True, False):
            print(json.dumps(check(name, speed=None if args.physical else 12.,
                                   gpu=args.gpu, negative=neg)), flush=True)
