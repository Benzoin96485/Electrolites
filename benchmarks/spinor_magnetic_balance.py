"""Independent real-space field calculations for a moving four-component basis."""
import argparse
import json

import numpy as np
from pyscf import dft, gto
import scipy.linalg as la
from scipy.special import erf

from electrolites import spinor_magnetism as sm
from electrolites._population import host
from .spinor_doublet import _dots
from .spinor_magnetism import molecule


def _quadrature(mol, gauge, balance, speed, origin, zeta, grid, pair):
    g = dft.gen_grid.Grids(mol)
    g.atom_grid, g.prune, g.alignment = grid, None, 1
    g.build()
    center = np.average(mol.atom_coords(), axis=0, weights=mol.atom_charges())
    r = g.coords-center
    w = g.weights.repeat(2)
    ao = dft.numint.eval_ao(mol, g.coords, deriv=1)
    sites = mol.atom_coords()-center
    dr = r[:, None]-sites
    radius = np.linalg.norm(dr, axis=-1)
    potential = np.zeros(len(r))
    nuclear = []
    for k, charge in enumerate(mol.atom_charges()):
        a = mol._env[mol._atm[k, gto.PTR_ZETA]]
        t = radius[:, k]
        potential -= charge*(erf(np.sqrt(a)*t) if a else 1.)/t
        x = np.sqrt(zeta[k])*t
        attenuation = erf(x)-2./np.sqrt(np.pi)*x*np.exp(-x*x) if zeta[k] else 1.
        nuclear.append(dr[:, k]*(attenuation/(speed*t**3))[:, None])
    p = -1j*_dots(ao[1:].transpose(1, 2, 0))
    orbitals = sites.repeat(np.diff(mol.aoslice_by_atom()[:, 2:4], axis=1).ravel(), axis=0)
    external = np.array([.22, -.43, .07]) if gauge == 'london' else origin-center

    def flat(f):
        return f.transpose(0, 2, 3, 1).reshape(2*len(r), 2*mol.nao)

    def dot(x, y, weight=w):
        return x.conj().T @ (weight[:, None]*y)

    def solve(field):
        # A laboratory gauge and its phase are both applied pointwise.
        # Differentiate the phase explicitly when applying momentum.
        a = .5*np.cross(field, r-external)
        q = .5*np.cross(field, orbitals-external) if gauge == 'london' else np.zeros_like(orbitals)
        phase = np.exp(-1j*(r @ q.T))[:, :, None, None]
        shift = ao[0, :, :, None, None]*_dots(a[:, None]-q)
        large = flat(phase*ao[0, :, :, None, None]*np.eye(2))
        pi = flat(phase*(p+shift))
        small = pi if balance == 'rmb' else flat(phase*p)
        ls = speed*dot(pi, small)
        h = np.block([[dot(large, large, w*potential.repeat(2)), ls],
                      [ls.conj().T, dot(small, small, w*(potential-2*speed**2).repeat(2))]])
        s = la.block_diag(dot(large, large), dot(small, small))
        k = 2*mol.nao+2*pair
        e, y = la.eigh(h, s, subset_by_index=(k, k+1))
        # Hellmann-Feynman derivative with respect to a nuclear moment.
        # Its vector potential does not enter the uniform-field basis.
        left = (large @ y[:2*mol.nao]).reshape(len(r), 2, 2)
        right = (small @ y[2*mol.nao:]).reshape(len(r), 2, 2)
        current = np.einsum('gai,gbi->gab', left.conj(), right)
        obs = []
        for f in nuclear:
            obs.append([np.einsum('gij,gij,g->', current, _dots(np.cross(v, f)), g.weights).real
                        for v in np.eye(3)])
        return e.mean(), np.array(obs)
    return solve


def real_space(label, *, gauge='london', balance='rmb', c=12., exponent=4.7, pair=0,
               grid=(40, 110), step=.006, gpu=False, diagonal=False):
    """Differentiate the two re-diagonalized states in a finite field."""
    m = molecule(label)
    origin = np.array([.31, .14, -.27]) if gauge == 'common' else None
    x = sm.one_electron(m, pair=pair, gauge=gauge, balance=balance, origin=origin,
                        magnetization=exponent, light_speed=c, gpu=gpu)
    solve = _quadrature(m, gauge, balance, c, origin, x.zeta, grid, pair)
    e0, _ = solve(np.zeros(3))
    chi, sigma = np.zeros((3, 3)), np.zeros((m.natm, 3, 3))

    def stencil(direction):
        values = [solve(a*step*direction) for a in (-2, -1, 1, 2)]
        energy = np.array([z[0]-e0 for z in values])
        moment = np.stack([z[1] for z in values])
        y = np.array([1., -16., -16., 1.])@energy/(12*step**2)
        z = np.einsum('i,ikj->kj', [1., -8., 8., -1.], moment)/(12*step)
        return y, z

    for i, d in enumerate(np.eye(3)):
        chi[i, i], sigma[:, i] = stencil(d)
        if not diagonal:
            for j in range(i):
                both = stencil(d+np.eye(3)[j])[0]
                chi[j, i] = chi[i, j] = .5*(both-chi[i, i]-chi[j, j])
    error = host(x.magnetizability)-chi
    return dict(label=label, gauge=gauge, balance=balance, c=c, exponent=exponent,
                pair=pair, grid=grid, step=step, gpu=gpu, diagonal=diagonal,
                energy=abs(x.energy-e0-m.energy_nuc()),
                chi=float(np.max(abs(error.diagonal() if diagonal else error))),
                shielding=float(np.max(abs(host(x.shielding)-sigma))))


def nonrelativistic(m):
    """One occupied spatial orbital in a London basis, no electron pairs."""
    v = m.intor_symmetric('int1e_nuc')
    e, u = la.eigh(v+m.intor_symmetric('int1e_kin'), m.intor_symmetric('int1e_ovlp'))
    o = u[:, 0]
    dm = np.outer(o, o)
    h = -.5*m.intor('int1e_giao_irjxp')
    h -= m.intor_asymmetric('int1e_ignuc', 3)
    h -= m.intor('int1e_igkin', comp=3)
    h += e[0]*m.intor_asymmetric('int1e_igovlp', 3)
    b = h @ o
    do = -((b@u[:, 1:])/(e[1:]-e[0]))@u[:, 1:].T

    def trace(name):
        return np.einsum('aij,ji->a', m.intor('int1e_'+name, comp=9), dm).reshape(3, 3)

    rr = trace('rr_origj')
    gl = trace('grjxp')
    chi = -.25*(np.eye(3)*rr.trace()-rr)-.5*(gl+gl.T)
    chi -= trace('ggkin')+trace('ggnuc')-e[0]*trace('ggovlp')
    chi -= 2.*(do@b.T)
    shielding = []
    for k in range(m.natm):
        with m.with_rinv_origin(m.atom_coord(k)):
            a = trace('giao_a11part')
            a -= np.eye(3)*a.trace()
            a += trace('a01gp')
            op = m.intor_asymmetric('int1e_prinvxp', 3)
            a += 2.*np.einsum('xq,ypq,p->xy', do, op, o)
        shielding.append(a)
    return chi, np.asarray(shielding)


def extrapolate(label, c=150., *, gpu=False):
    m = molecule(label)
    x = [sm.one_electron(m, gauge='london', balance='rmb', magnetization='point',
                         gpu=gpu, light_speed=s) for s in (c, 2*c, 4*c)]
    y, z = nonrelativistic(m)

    def limit(values, target):
        a, b, d = values
        delta = (d+(d-b)/3.)-target
        last = ((a-20.*b+64.*d)/45.)-target
        return [float(np.max(abs(v))) for v in (a-target, d-target, delta, last)]
    return dict(label=label, c=c, gpu=gpu,
                chi=limit([host(r.magnetizability) for r in x], y),
                sigma=limit([host(r.shielding)*r.speed**2 for r in x], z))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', default='H2+', choices=['H', 'H2+', 'H3', 'HeH', 'LiH'])
    p.add_argument('--grid', type=int, nargs=2, default=[75, 434])
    p.add_argument('--gauge', choices=['london', 'common'], default='london')
    p.add_argument('--balance', choices=['rmb', 'rkb'], default='rmb')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--step', default=.006, type=float)
    p.add_argument('--point', action='store_true')
    p.add_argument('--pair', type=int, default=0)
    p.add_argument('--limit', action='store_true')
    args = p.parse_args()
    if args.limit:
        ans = extrapolate(args.label, gpu=args.gpu)
    else:
        ans = real_space(args.label, gauge=args.gauge, balance=args.balance,
                         gpu=args.gpu, grid=tuple(args.grid), step=args.step, pair=args.pair,
                         exponent='point' if args.point else 4.7)
    print(json.dumps(ans))
