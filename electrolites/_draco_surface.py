"""Analytic iSwiG derivatives in independent (position, radius) coordinates."""
import numpy as np
from pyscf.dft import gen_grid
from scipy.special import erf

from . import drop, moist


def topology(solvent):
    """Active angular labels and relative margin to the anchor deletion rule."""
    s = solvent._host
    level = drop.SvdW(s['atom_coords'], s['R_J'])
    grid = gen_grid.MakeAngularGrid(s['ng'])
    index, margin = drop._anchors(level, grid, width_table=solvent.width_table,
                                  switch_cutoff=solvent.switch_cutoff, audit=True,
                                  pruning=s._state['pruning'] if isinstance(s, drop.Surface) else None)
    if margin < 1.e-8:
        raise ValueError('a surface anchor lies on the hard screening cutoff')
    if 'anchor' in s:  # DROP may keep several projections of an anchor
        return s['anchor'].copy(), margin
    if len(index) != len(s['area']) or not np.array_equal(
            grid[index % len(grid), :3], s['norm_vec']):
        raise ValueError('inconsistent iSwiG surface and angular labels')
    return index, margin


def _relative(d, na, nb=0.):
    """r = |d| and its first derivatives, d = Xa + Ra na - Xb - Rb nb."""
    r = np.maximum(np.linalg.norm(d, axis=1), 1.e-30)
    linear = np.empty((len(d), 3, 8))
    linear[:, :, :3] = np.eye(3)
    linear[:, :, 3] = na
    linear[:, :, 4:7] = -np.eye(3)
    linear[:, :, 7] = -nb
    return r, np.einsum('gi,gij->gj', d/r[:, None], linear), linear


def _add(out, a, b, h):
    # Atom labels can agree even when the grid points differ.
    for i, x in enumerate((a, b)):
        for j, y in enumerate((a, b)):
            out[4*x:4*x+4, 4*y:4*y+4] += h[4*i:4*i+4, 4*j:4*j+4]


def _off_diagonal(r, dr, linear, x, wa, wb, ra, rb, weight):
    """Gradient and weighted Hessian of erf(x r)/r. The Gaussian variances
    wa, wb scale as Ra^2, Rb^2. A constant width contributes to x alone.
    """
    _, kr, krr, kx, krx = moist._kernel(np, r, x, 0.)
    kxx = -2.*x*r*r*kx
    dx = np.zeros_like(dr)
    dx[:, 3] = -x**3*wa/ra
    dx[:, 7] = -x**3*wb/rb
    first = kr[:, None]*dr+kx[:, None]*dx
    # Combine the radial Hessian and the curvature of x before contraction.
    isotropic = kr/r
    a, b, c = (weight*k for k in (krr-isotropic, krx, kxx+3.*kx/x))
    h = np.einsum('g,gki,gkj->ij', weight*isotropic, linear, linear, optimize=True)
    h += dr.T @ (a[:, None]*dr+b[:, None]*dx)
    h += dx.T @ (b[:, None]*dr+c[:, None]*dx)
    h[3, 3] += weight @ (kx*dx[:, 3])/ra
    h[7, 7] += weight @ (kx*dx[:, 7])/rb
    return first, h


def _outer(a, b):
    return a[:, :, None]*b[:, None, :]


def _switch(d, normal, xi, ra, rb):
    """First and second derivatives of minus log of a single iSwiG factor."""
    r, dr, linear = _relative(d, normal)
    if (r < 1.e-10).any():
        raise ValueError('iSwiG point coincides with an atomic center')
    d2r = (linear.transpose(0, 2, 1) @ linear-_outer(dr, dr))/r[:, None, None]
    f = 1.-.5*(erf(xi*(rb-r))+erf(xi*(rb+r)))
    f1, f2 = np.zeros_like(dr), np.zeros_like(d2r)
    for sign in (-1., 1.):
        y = xi*(rb+sign*r)
        slope = -np.exp(-y*y)/np.sqrt(np.pi)
        dy = sign*xi[:, None]*dr
        dy[:, 7] += xi
        dy[:, 3] -= y/ra
        d2y = sign*xi[:, None, None]*d2r
        # xi is proportional to 1/Ra. Differentiating Ra*y cancels xi.
        d2y[:, 3, :] -= dy/ra
        d2y[:, :, 3] -= dy/ra
        f1 += slope[:, None]*dy
        f2 += slope[:, None, None]*(d2y-2.*y[:, None, None]*_outer(dy, dy))
    if (f <= 0.).any():
        raise ValueError('vanishing iSwiG factor on an active point')
    log1 = -f1/f[:, None]
    return log1, _outer(log1, log1)-f2/f[:, None, None]


def _diagonal(s, u, first, second):
    """Sii = sqrt(2/pi) xi_i / product_j Fij. Differentiate log Sii."""
    centers, radii = s['atom_coords'], s['R_J']
    for a, (lo, hi) in enumerate(s['gslice_by_atom']):
        if hi == lo:
            continue
        ia = slice(lo, hi)
        xyz = slice(4*a, 4*a+4)
        r = radii[a]
        xi = s['charge_exp'][ia]
        diagonal = np.sqrt(2./np.pi)*xi/s['switch_fun'][ia]
        w = diagonal*u[ia]**2
        ds = np.zeros_like(first[ia])
        ds[:, 4*a+3] = -1./r
        second[4*a+3, 4*a+3] += w.sum()/r**2
        for b, (center, radius) in enumerate(zip(centers, radii)):
            if a == b:
                continue
            d = s['grid_coords'][ia]-center
            g, h = _switch(d, s['norm_vec'][ia], xi, r, radius)
            ds[:, xyz] += g[:, :4]
            ds[:, 4*b:4*b+4] += g[:, 4:]
            _add(second, a, b, np.einsum('g,gij->ij', w, h))
        first[ia] = (diagonal*u[ia])[:, None]*ds
        second += ds.T @ (w[:, None]*ds)


def matrix(s, u, block_size):
    """Return (S_z u, u^T S_zz u), streamed over pairs of angular patches."""
    radii = s['R_J']
    coords, normal = s['grid_coords'], s['norm_vec']
    variance = 1./s['charge_exp']**2
    first = np.zeros((len(u), 4*len(radii)))
    second = np.zeros((first.shape[1],)*2)
    _diagonal(s, u, first, second)
    for a, (start, stop) in enumerate(s['gslice_by_atom']):
        for b, (lo, hi) in enumerate(s['gslice_by_atom']):
            if b < a or hi == lo:
                continue
            step = max(1, block_size//(hi-lo))
            for i in range(start, stop, step):
                ia = slice(i, min(stop, i+step))
                ib = slice(lo, hi)
                na, nb = ia.stop-i, hi-lo
                ii = np.repeat(np.arange(i, ia.stop), nb)
                jj = np.tile(np.arange(lo, hi), na)
                wa, wb = variance[ii], variance[jj]
                x = 1./np.sqrt(wa+wb)
                r, dr, linear = _relative(coords[ii]-coords[jj], normal[ii], normal[jj])
                w = u[ii]*u[jj]
                if a == b:
                    r[ii == jj], w[ii == jj] = 1., 0.
                else:
                    w *= 2.
                g, h = _off_diagonal(r, dr, linear, x, wa, wb, radii[a], radii[b], w)
                if a == b:
                    g[ii == jj] = 0.
                g = g.reshape(na, nb, 8)
                row = np.einsum('ijx,j->ix', g, u[ib])
                first[ia, 4*a:4*a+4] += row[:, :4]
                first[ia, 4*b:4*b+4] += row[:, 4:]
                if a != b:
                    col = np.einsum('ijx,i->jx', g, u[ia])
                    first[ib, 4*a:4*a+4] += col[:, :4]
                    first[ib, 4*b:4*b+4] += col[:, 4:]
                _add(second, a, b, h)
    return first, second


def nuclear(solvent, u):
    """Nuclear share of (v_z, u^T v_zz) in the same 4N coordinates."""
    s = solvent._host
    centers, radii = s['atom_coords'], s['R_J']
    first = np.zeros((len(u), 4*len(radii)))
    second = np.zeros((first.shape[1],)*2)
    for a, (lo, hi) in enumerate(s['gslice_by_atom']):
        if hi == lo:
            continue
        ia = slice(lo, hi)
        x = np.sqrt(solvent._exponent[ia])
        wa = 0. if solvent.point_potential else 1./x**2
        for b, z in enumerate(solvent.mol.atom_charges()):
            d = s['grid_coords'][ia]-centers[b]
            args = _relative(d, s['norm_vec'][ia])
            g, h = _off_diagonal(*args, x, wa, 0., radii[a], radii[b], z*u[ia])
            first[ia, 4*a:4*a+4] += z*g[:, :4]
            first[ia, 4*b:4*b+4] += z*g[:, 4:]
            _add(second, a, b, h)
    return first, second
