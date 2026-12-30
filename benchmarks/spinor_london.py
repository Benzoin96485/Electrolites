"""Independent spinor-integral and determinant tests for moving magnetic bases."""
import argparse
import itertools
import json
import time

import numpy as np
import scipy.linalg as la
from scipy.special import erf
from pyscf import dft, gto

from electrolites import spinor_doublet as sd, x2c_spinor as sp
from electrolites._population import host
from .spinor_doublet import _dots, _time_reverse, maximum, trimer, xp_stack


def _one(m, c, london, rmb):
    """Full complex spherical spinor matrices in the unscaled small basis."""
    def one(name):
        return m.intor('int1e_'+name+'_spinor')

    k = one('spsp')
    h = np.block([[one('nuc'), c*k], [c*k, one('spnucsp')-2*c*c*k]])
    s = la.block_diag(one('ovlp'), k)
    key = 'giao_' if london else 'cg_'
    a = one(key+'sa10sp')
    overlap = np.zeros((3, *s.shape), dtype=complex)
    core = np.zeros_like(overlap)
    for i in range(3):
        u = a[i]
        ll = ss = np.zeros_like(k)
        if rmb:
            u = u+u.conj().T
            ss = one(key+'sa10nucsp')[i]
            ss = ss+ss.conj().T-2*c*c*u
            overlap[i, len(k):, len(k):] = u
        if london:
            t = one('spgsp')[i]
            overlap[i] += la.block_diag(one('govlp')[i], t)
            ll = one('gnuc')[i]
            ss = ss + one('spgnucsp')[i]-2*c*c*t
            u = u+t
        core[i] = np.block([[ll, c*u], [c*u.conj().T, ss]])
    return s, h, overlap, core


def _eri(m, london, rmb):
    """Build the full complex spinor tensors including all four slots."""
    if m.nao > 14:
        raise ValueError('full spinor check is for small molecules')
    ll, s = slice(None, 2*m.nao), slice(2*m.nao, None)
    g = np.zeros((4*m.nao,)*4, dtype=complex)
    change = np.zeros((3, *g.shape), dtype=complex)
    g[ll, ll, ll, ll] = m.intor('int2e_spinor')
    g[s, s, ll, ll] = m.intor('int2e_spsp1_spinor')
    g[ll, ll, s, s] = g[s, s, ll, ll].transpose(2, 3, 0, 1)
    g[s, s, s, s] = m.intor('int2e_spsp1spsp2_spinor')
    if rmb:
        name = 'int2e_'+('giao' if london else 'cg')+'_sa10sp1'
        change[:, s, s, ll, ll] = m.intor(name+'_spinor')
        change[:, s, s, s, s] = m.intor(name+'spsp2_spinor')
        change += change.transpose(0, 2, 1, 4, 3).conj()
    if london:
        for i, a in [(ll, 'g1'), (s, 'spgsp1')]:
            for j, b in [(ll, ''), (s, 'spsp2')]:
                change[:, i, i, j, j] += m.intor('int2e_'+a+b+'_spinor')
    return g, change+change.transpose(0, 3, 4, 1, 2)


def _project(a, b, s, h, g, ds, dh, dg):
    def eri(raw):
        return np.einsum('...ijkl,ip,jq,kr,lt->...pqrt',
                         raw, a.conj(), b, a.conj(), b, optimize=True)

    u = a.conj().T
    return u@s@b, u@h@b, eri(g), u@ds@b, u@dh@b, eri(dg)


def _expand(s, h, g, energy):
    """Full permutation sum for H - E S. No overlap inverses or SVD."""
    n = len(s)
    if n > 7:
        raise ValueError('explicit permutations require at most seven electrons')
    rows = np.arange(n)
    cols = np.asarray(list(itertools.permutations(rows)))
    signs = np.linalg.det(np.eye(n)[cols])
    overlap = s[rows, cols]
    out = -energy*np.prod(overlap, axis=1)
    for i in rows:
        out += h[i, cols[:, i]]*np.prod(overlap[:, rows != i], axis=1)
        for j in range(i):
            keep = (rows != i) & (rows != j)
            out += g[i, cols[:, i], j, cols[:, j]]*np.prod(overlap[:, keep], axis=1)
    return signs@out


def finite(s, h, g, ds, dh, dg, energy, step=.002):
    """Displace the AO matrices along the full complex integral tangent."""
    def diff(t):
        def value(k, dt):
            return _expand(s+dt*ds[k], h+dt*dh[k], g+dt*dg[k], energy)
        return np.array([(value(i, t)-value(i, -t))/t for i in range(3)])

    wide, narrow = diff(step), diff(.5*step)
    return (4*narrow-wide)/3., maximum(wide-narrow)


def system(label):
    if label in ('h3', 'p'):
        return trimer(label == 'p')
    if label == 'li':
        return gto.M(atom='Li .2 0 .31; H -.71 .21 .1; H .88 .02 -.26',
                     basis='sto-3g', spin=1, verbose=0)
    if label == 'b':
        return gto.M(atom='B .17 .09 .32; H -.91 .17 .03; H .91 .02 -.12',
                     basis='sto-3g', spin=1, verbose=0)
    raise ValueError(label)


def reference(state, gauge, balance, origin=None, step=.002):
    m, c = state.mol, state._system.c
    london, rmb = gauge == 'london', balance == 'rmb'
    xyz = m.atom_coords()
    middle = np.average(xyz, axis=0, weights=m.atom_charges())
    if london:
        m = m.set_geom_(xyz-middle, unit='Bohr', symmetry=False, inplace=False)
    elif origin is None:
        origin = middle
    t = np.vstack(m.sph2spinor_coeff())
    u = la.block_diag(t, t)
    occ = host(xp_stack(state)@state.mo_coeff[:, :m.nelectron])
    a = u.conj().T@occ
    b = _time_reverse(m, a)
    rev = u.conj().T@host(sd._partner(occ))
    if maximum(b+rev) < 1.e-10:
        b = -b
    if maximum(b-rev) > 1.e-10:
        raise ArithmeticError('inconsistent time reversal maps')
    with m.with_common_orig(np.zeros(3) if london else origin):
        s, h, ds, dh = _one(m, c, london, rmb)
        g, dg = _eri(m, london, rmb)
    out = np.empty((3, 2, 2), dtype=complex)
    delta = change = 0.
    for i, left in enumerate((a, b)):
        for j, right in enumerate((a, b)):
            v = _project(left, right, s, h, g, ds, dh, dg)
            e = state.e_tot-m.energy_nuc()
            delta = max(delta, abs(_expand(*v[:3], e)))
            out[:, i, j], err = finite(*v, e, step)
            change = max(change, err)
    return out, float(delta), change


def check(label='h3', *, gauge='london', balance='rmb', light_speed=12., gpu=False, step=.002):
    state = sp.solve(system(label), light_speed=light_speed, gpu=gpu)
    opts = dict(gauge=gauge, balance=balance, origin=None if gauge == 'london' else (.31, .03, -.17))
    t = time.perf_counter()
    y = sd.project(state, **opts)
    seconds = time.perf_counter()-t
    z, e, change = reference(state, step=step, **opts)
    diff = z-y.zeeman
    return dict(label=label, gauge=gauge, balance=balance, gpu=gpu, seconds=seconds,
                energy=e, field_change=change, diagonal=maximum(diff[:, 0, 0]),
                transition=maximum(diff[:, 0, 1]), maximum=maximum(diff),
                g=y.principal_magnitudes.tolist())


def _orbitals(m, coeff, xyz, origin, rmb):
    """Dirac spinors, covariant upper kinetic action and their B tangents."""
    ao = dft.numint.eval_ao(m, xyz, deriv=1)
    u = coeff.reshape(2, 2, m.nao, -1)
    n = coeff.shape[-1]
    zero = np.zeros((len(xyz), 2, n), dtype=complex)
    val = np.zeros((3, *zero.shape), dtype=complex)
    dv = np.zeros((3, *val.shape), dtype=complex)
    for center, (_, _, lo, hi) in zip(m.atom_coords(), m.aoslice_by_atom()):
        co = u[:, :, lo:hi, :]
        phi = np.einsum('gi,asip->agsp', ao[0, :, lo:hi], co)
        grad = -1j*np.einsum('xgi,asip->agsxp', ao[1:, :, lo:hi], co)
        sp0 = grad[:, :, 0, 2]+grad[:, :, 1, 0]-1j*grad[:, :, 1, 1]
        sp1 = grad[:, :, 0, 0]+1j*grad[:, :, 0, 1]-grad[:, :, 1, 2]
        kin = np.stack([sp0, sp1], axis=2)
        piece = np.stack([phi[0], kin[0], kin[1]])
        val += piece
        for k, axis in enumerate(np.eye(3)):
            if origin is None:
                phase = -.5j*(xyz@np.cross(axis, center))
                dv[k] += piece*phase[None, :, None, None]
            a = xyz-(center if origin is None else origin)
            op = .5*_dots(np.cross(axis, a))
            dv[k, 1] += op@phi[0]
            if rmb:
                dv[k, 2] += op@phi[1]
    return val, dv


def _coulomb(m, spinors, xyz):
    """Potential at each grid point from the undifferentiated second electron."""
    n = spinors.shape[1]
    v = np.zeros((len(xyz), n, n), dtype=complex)
    for name, u in zip(('grids', 'grids_spvsp'), np.split(spinors, 2)):
        raw = m.intor('int1e_'+name+'_spinor', grids=xyz)
        v += u.conj().T@raw@u
    return v


def _grid(m, c, pair, origin, rmb, grid):
    """One real-space integration, with the second electron integrated analytically."""
    n = pair.shape[1]
    s = np.zeros((4, n, n), dtype=complex)
    h = np.zeros_like(s)
    g = np.zeros((4, n, n, n, n), dtype=complex)
    t = np.vstack(m.sph2spinor_coeff())
    spinors = la.block_diag(t, t).conj().T@pair
    q = dft.gen_grid.Grids(m)
    q.atom_grid, q.prune, q.alignment = grid, None, 1
    q.build()

    def density(a, b):
        return a.conj().swapaxes(-1, -2)@b

    for start in range(0, len(q.coords), 4096):
        xyz, w = q.coords[start:start+4096], q.weights[start:start+4096]
        pot = np.zeros(len(w))
        for i, (center, charge) in enumerate(zip(m.atom_coords(), m.atom_charges())):
            r = np.linalg.norm(xyz-center, axis=1)
            a = m._env[m._atm[i, gto.PTR_ZETA]]
            pot -= charge*(erf(np.sqrt(a)*r) if a else 1.)/r
        v = _coulomb(m, spinors, xyz).reshape(len(w), -1)
        (large, p, u), dv = _orbitals(m, pair, xyz, origin, rmb)
        for i in range(4):
            if i == 0:
                ll, ss, ls = density(large, large), density(u, u), density(p, u)
            else:
                dl, dp, du = dv[i-1]
                ll = density(dl, large)+density(large, dl)
                ss = density(du, u)+density(u, du)
                ls = density(dp, u)+density(p, du)
            rho = (ll+ss)*w[:, None, None]
            s[i] += rho.sum(axis=0)
            h[i] += np.einsum('g,gij->ij', pot, rho)
            h[i] += np.einsum('g,gij->ij', w, c*(ls+ls.conj().transpose(0, 2, 1))-2*c*c*ss)
            g[i] += (rho.reshape(len(w), -1).T@v).reshape((n,)*4)
    g[1:] += g[1:].transpose(0, 3, 4, 1, 2).copy()
    return s, h, g


def grid_check(label='h3', *, gauge='london', balance='rmb', light_speed=12.,
               gpu=False, step=.002, grid=(55, 302)):
    """Reconstruct all one- and two-body first derivatives by quadrature."""
    from electrolites import _spinor_magnetic as mld
    state = sp.solve(system(label), light_speed=light_speed, gpu=gpu)
    m = state.mol
    if m.nelectron > 3:
        raise ValueError('use three electrons for real-space control')
    origin = None if gauge == 'london' else np.asarray([.31, .03, -.17])
    y = sd.project(state, gauge=gauge, balance=balance, origin=origin)
    c = xp_stack(state)@state.mo_coeff[:, :m.nelectron]
    pair = np.hstack([host(c), host(sd._partner(c))])
    if origin is None:
        r = m.atom_coords()
        r -= np.average(r, weights=m.atom_charges(), axis=0)
        m = m.set_geom_(r, unit='Bohr', symmetry=False, inplace=False)
    sys = state._system
    _, _, x, v = mld._weights(sys, c, sd._metric(sys), state.e_tot-state.e_nuclear)
    eri = mld._interaction(sys, m, origin, balance, y.densities[0, 0], x, v)
    s, h, g = _grid(m, light_speed, pair, origin, balance == 'rmb', tuple(grid))
    t = slice(None, m.nelectron)
    energy = state.e_tot-state.e_nuclear
    e0 = err = e2 = 0.
    for j, u in enumerate((t, slice(m.nelectron, None))):
        a, b, d = s[:, t, u], h[:, t, u], g[:, t, u, t, u]
        e0 = max(e0, abs(_expand(a[0], b[0], d[0], energy)))
        z, _ = finite(a[0], b[0], d[0], a[1:], b[1:], d[1:], energy, step)
        err = max(err, maximum(y.zeeman[:, 0, j]-z))
        de = [2.*_expand(a[0], np.zeros_like(b[0]), x, 0.) for x in d[1:]]
        e2 = max(e2, maximum(eri[j]-de))
    return dict(label=label, gauge=gauge, balance=balance, gpu=gpu, grid=grid,
                energy=float(e0), eri=e2, maximum=err)


def diagonal(label='oh', *, gauge='london', balance='rmb', gpu=False):
    """Independent four-component magnetic Fock contractions in PySCF."""
    from pyscf.prop.nmr import dhf
    from .x2c_spinor import molecule

    m = system(label) if label in ('p', 'b', 'h3', 'li') else molecule(label)
    state = sp.solve(m, gpu=gpu, conv_tol_grad=2.e-10)
    sys = state._system
    c = sys.c
    t0 = time.perf_counter()
    pair = sd.project(state, [], gauge=gauge, balance=balance, frame="pair")
    elapsed = time.perf_counter()-t0
    # Convert RKB coefficients to PySCF's 1/(2c) small-component scaling.
    t = np.vstack(m.sph2spinor_coeff())
    v = la.block_diag(t, 2.*c*t)
    occ = v.conj().T@host(xp_stack(state)@state.mo_coeff[:, :m.nelectron])
    d = occ@occ.conj().T
    reverse = _time_reverse(m, occ)
    dr = reverse@reverse.conj().T
    w = (occ*host(state.mo_energy[:m.nelectron]))@occ.conj().T
    if pair.origin is None:
        xyz = m.atom_coords()
        xyz -= np.average(xyz, weights=m.atom_charges(), axis=0)
        m = m.set_geom_(xyz, unit='Bohr', symmetry=False, inplace=False)
    with m.with_common_orig(np.zeros(3) if pair.origin is None else pair.origin):
        core = dhf.make_h10(m, np.zeros_like(d), pair.origin, balance)
        # The NMR helper exploits time-reversal symmetry of its input.
        # For the time-odd energy only the mixed contraction of D+ and
        # D- survives. Evaluate one Fock derivative at the even density.
        fock = dhf.make_h10(m, .5*(d+dr), pair.origin, balance)
        direct = dhf.make_h10(m, d, pair.origin, balance)
        overlap = dhf.make_s10(m, pair.origin, balance)

    def trace(op, dm):
        return np.einsum('xij,ji->x', op, dm)
    raw = 2.*trace(core, d)
    interaction = trace(fock-core, d-dr)
    metric = -2.*trace(overlap, w)
    diff = maximum(raw+interaction+metric-pair.zeeman[:, 0, 0])
    return dict(label=label, gpu=gpu, gauge=gauge, balance=balance, nao=m.nao,
                residual=state.residual, energy=state.e_tot, maximum=diff, seconds=elapsed,
                unsplit_error=maximum(trace(direct-core, d)-interaction),
                one=raw.real.tolist(), eri=interaction.real.tolist(), metric=metric.real.tolist(),
                zeeman=pair.zeeman[:, 0, 0].real.tolist(), g=pair.principal_magnitudes.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', default='h3', choices=['h3', 'p', 'li', 'b'])
    p.add_argument('--gauge', default='london', choices=['common', 'london'])
    p.add_argument('--balance', default='rmb', choices=['rmb', 'rkb'])
    p.add_argument('--light-speed', type=float, default=12.)
    p.add_argument('--step', type=float, default=.002)
    p.add_argument('--gpu', action='store_true')
    controls = p.add_mutually_exclusive_group()
    controls.add_argument('--grid', type=int, nargs=2)
    controls.add_argument('--pyscf', choices=['one', 'h3', 'p', 'li', 'b', 'oh', 'nh2', 'ph2'])
    opts = vars(p.parse_args())
    grid = opts.pop('grid')
    compare = opts.pop('pyscf')
    if compare is not None:
        print(json.dumps(diagonal(compare, **{k: opts[k] for k in ('gauge', 'balance', 'gpu')})))
        return
    print(json.dumps(check(**opts) if grid is None else grid_check(grid=grid, **opts)))


if __name__ == '__main__':
    main()
