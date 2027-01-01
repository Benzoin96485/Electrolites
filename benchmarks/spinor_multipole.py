"""Four-spinor field and geometry derivatives in a quadratic electric field."""
import argparse
import json

import numpy as np
from pyscf import dft
import scipy.linalg as la

from electrolites import spinor_multipole as sm, x2c_spinor as sp
from electrolites._population import host
from .spinor_hessian import _diff, molecule
from .spinor_raman import maximum


def check(label, gpu=False, speed=12., step=.0005):
    m = molecule(label)
    rng = np.random.default_rng(1016)
    origin = (.24, -.32, .15)
    f = rng.normal(size=9)*.0004
    direction = rng.normal(size=9)
    direction /= np.linalg.norm(direction)
    disp = rng.normal(size=(m.natm, 3))
    disp /= np.linalg.norm(disp)

    def solve(field, shift=0.):
        mol = m.set_geom_(m.atom_coords()+shift*disp, unit='Bohr', inplace=False)
        return sp.solve(mol, light_speed=speed, origin=origin, gpu=gpu, field=field[:3],
                        qfield=field[3:], conv_tol=1.e-13,
                        conv_tol_grad=1.e-11 if speed else 5.e-10)

    def observe(s):
        a = sm.moments(s)
        return np.concatenate((a['dipole'], a['quadrupole']))

    ref = solve(f)
    h = ref.hessian(components=True)
    mp = ref.multipole(density=True)
    mu, response = host(mp.moments), host(mp.matrix)

    def field(t):
        s = solve(f+t*direction)
        return s.e_tot, observe(s), host(s.rkb_density), s.gradient(translation=False)

    def moved(t):
        s = solve(f, t)
        return s.e_tot, observe(s), s.gradient(translation=False)

    de, dm, dd, dg = _diff(field, step/2)
    e, p, g = _diff(moved, step)
    error = dd-np.einsum('a,aij->ij', direction, host(mp.rkb_density))
    # A displaced one-electron SCF can rotate within its Kramers pair.
    even = .5*(error+sp.time_reversal(error, components=4))
    return dict(label=label, gpu=gpu, speed=speed, field_energy=abs(de+mu@direction),
                density=maximum(error), even_density=maximum(even),
                susceptibility=maximum(dm-response@direction), gradient=abs(e-np.sum(ref.gradient()*disp)),
                hessian=maximum(g-np.einsum('abxy,by->ax', h.total, disp)),
                dipole=maximum(p[:3]-np.einsum('ax,axy->y', disp, h.response.dipole)),
                mixed=abs(p@direction+np.sum(dg*disp)), asymmetry=h.asymmetry)


def grid_check(label, gpu=False, level=5, proatoms='auto'):
    """Direct spherical spinor amplitudes, plus Hirshfeld integration defects."""
    m = molecule(label)
    s = sp.solve(m, light_speed=12., gpu=gpu, field=(.001, -.002, .001), conv_tol_grad=1.e-11)
    kw = dict(frequency=.053, damping=.007, origin=(.2, -.1, .3))
    grid = dft.gen_grid.Grids(m)
    grid.level = level
    grid.build(with_non0tab=False)
    r = sm.atomic(s, grids=grid, proatoms=proatoms, **kw)
    full = s.multipole(density=True, **kw)
    u = np.vstack(m.sph2spinor_coeff())
    w = la.block_diag(u, u)
    dm = w.conj().T@np.concatenate((host(s.rkb_density)[None], host(full.rkb_density)))@w
    total = np.zeros((10, 10), dtype=complex)
    for start in range(0, len(grid.coords), 2048):
        coords = grid.coords[start:start+2048]
        weights = grid.weights[start:start+2048]
        large = m.eval_gto('GTOval_spinor', coords)
        small = m.eval_gto('GTOval_sp_spinor', coords)
        k = large.shape[-1]

        def density(a, d):
            return np.einsum('sgi,xij,sgj->xg', a, d, a.conj(), optimize=True)
        rho = density(large, dm[:, :k, :k])+density(small, dm[:, k:, k:])
        x, y, z = (coords-kw['origin']).T
        poly = np.stack([np.ones_like(x), x, y, z, x*x, y*y, z*z, x*y, x*z, y*z])
        total -= (rho*weights)@poly.T
    total[0, 0] += sum(m.atom_charges())
    from electrolites.multipole import _nuclear
    total[0, 1:] += _nuclear(m, kw['origin'])
    projected = np.concatenate((r['charges'][:, None], r['dipole'], r['quadrupole']), axis=1)
    response = np.concatenate((r['charge_response'][:, None], r['response']), axis=1)
    return dict(label=label, gpu=gpu, level=level, model=r['proatoms'],
                spherical_moments=maximum(total[0]-projected.sum(0)),
                spherical_derivatives=maximum(total[1:]-response.sum(0).T),
                **{k: maximum(v) for k, v in r.items() if k.endswith('_error')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--physical', action='store_true')
    p.add_argument('--grid', type=int)
    p.add_argument('--label', nargs='+', default=['water', 'cart', 'HeH', 'LiH', 'H2+'])
    args = p.parse_args()
    for name in args.label:
        if args.grid is None:
            print(json.dumps(check(name, args.gpu, None if args.physical else 12.)))
        elif name != 'cart':
            print(json.dumps(grid_check(name, args.gpu, args.grid)))
