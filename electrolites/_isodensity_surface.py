"""Analytic first and weighted second derivatives of a density contour.

Each anchor family sees only the anchor, its switch and the spatial density
Taylor coefficients at its stationary projections. Eliminate the four
projection variables by implicit differentiation in this small space, then
transform the derivatives to nuclei and symmetric density matrix elements.
"""
from collections import Counter
from itertools import combinations_with_replacement, product

import numpy as np

from . import _pressure_drop as projection
from . import drop, isodensity
from ._population import array_module, host, real_array
from ._pressure_drop import _Jet
from ._pressure_hessian import _near_cutoff


class Coordinates:
    """Z = (Cartesian centers, P_ii and P_ij + P_ji in lower triangle order).

    Each density gradient entry is an ordinary symmetric Fock matrix
    element. No density is scaled or constrained to remain idempotent.
    """

    def __init__(self, mol):
        self.mol = mol
        self.i, self.j = np.tril_indices(mol.nao)
        self.n = 3*mol.natm
        self.size = self.n+len(self.i)
        self.start = mol.aoslice_by_atom()[:, 2]

    def pack(self, dm):
        xp = array_module(dm)
        dm = real_array(xp, dm, 'total density perturbation')
        if dm.ndim < 2 or dm.shape[-2:] != (self.mol.nao,)*2:
            raise ValueError('expected a total AO density perturbation or a batch')
        i, j = self.i, self.j
        p = dm[..., i, j]+dm[..., j, i]
        p[..., i == j] *= .5
        return p

    def expand(self, values):
        out = array_module(values).empty(values.shape[:-1]+(self.mol.nao,)*2)
        out[..., self.i, self.j] = out[..., self.j, self.i] = values
        return out

    def action(self, kernel):
        """Return an AO action, with the packed kernel optionally preloaded on a device."""
        def response(dm1):
            xp = array_module(dm1)
            return self.expand(self.pack(dm1) @ xp.asarray(kernel))
        return response

    def results(self, h, g=None):
        n = self.n
        if not np.isfinite(h).all() or (g is not None and not np.isfinite(g).all()):
            raise RuntimeError('nonfinite isodensity response')
        asym = float(abs(h-h.T).max())
        if asym > max(1.e-8, 1.e-8*abs(h).max()):
            raise RuntimeError('asymmetric isodensity response, check the surface')
        h = .5*(h+h.T)
        k = h[n:, n:].copy()

        result = dict(hessian=h[:n, :n].copy().reshape(n//3, 3, n//3, 3).transpose(0, 2, 1, 3),
                      fock1=self.expand(h[:n, n:].reshape(n//3, 3, -1)),
                      response=self.action(k), density_kernel=k, fixed_asymmetry=asym)
        if g is not None:
            result.update(gradient=g[:n].reshape(-1, 3), fock=self.expand(g[n:]))
        return result


# PySCF stores the unique Cartesian derivatives in lexicographic order.
_AXES = tuple(a for n in range(5) for a in combinations_with_replacement(range(3), n))
_INDEX = {a: i for i, a in enumerate(_AXES)}


def _shift(i, *axes):
    return _INDEX[tuple(sorted(_AXES[i]+axes))]


def _partitions(axes):
    """Leibniz rule for the two AO factors, preserving multiplicities."""
    terms = Counter()
    for partition in product(range(2), repeat=len(axes)):
        terms[tuple(_INDEX[tuple(x for x, p in zip(axes, partition) if p == i)]
                    for i in range(2))] += 1
    return [(i, j, c) for (i, j), c in terms.items()]


_TERMS = tuple(map(_partitions, _AXES))
_FIRST = np.array([[_shift(i, x) for x in range(3)] for i in range(20)])
_SECOND = _FIRST[_FIRST[:10]]


class Density:
    """Spatial derivatives through order four and their moving-basis pullback."""

    def __init__(self, level, xyz, z, dm):
        self.z, self.dm = z, dm
        for atom, radius in zip(level.core, level.fill):
            if np.any(np.linalg.norm(xyz-level.centers[atom], axis=1) <= radius):
                raise ValueError('isodensity projection inside an ECP core')
        kind = 'cart' if z.mol.cart else 'sph'
        self.ao = ao = z.mol.eval_gto(f'GTOval_{kind}_deriv4', xyz)
        mixed = ao @ dm
        self.values = np.empty((len(xyz), 35))
        self.first = np.zeros((len(xyz), 20, z.size))
        for i, terms in enumerate(_TERMS):
            value = 0.
            for left, right, mult in terms:
                value += mult*np.einsum('gi,gi->g', ao[left], mixed[right])
                if i >= 20:
                    continue
                # The nuclei translate both basis functions. Use symmetry
                # of the reference density and of the Leibniz sum.
                x = ao[_FIRST[left]]*mixed[right]
                self.first[:, i, :z.n].reshape(len(xyz), -1, 3)[:] -= (
                    2*mult*np.add.reduceat(x, z.start, axis=2).transpose(1, 2, 0))
                self.first[:, i, z.n:] += mult*ao[left][:, z.i]*ao[right][:, z.j]
            self.values[:, i] = value
        if np.min(self.values[:, 0]) <= 0.:
            raise ValueError('a positive density is required at each stationary projection')
        self.rho0 = level.rho0

    def second(self, weights, result):
        """Add weighted fixed-point d²rho/dR² and d²rho/dR dP.

        The shape and the projection depend at first order on coefficients
        through spatial order two. The order-three coefficients only enter
        via mixed terms with the motion of the projected point.
        """
        z, ao = self.z, self.ao
        if np.any(weights[:, 10:]):
            raise RuntimeError('unexpected third spatial derivative in density pullback')
        first = np.zeros((3, z.mol.nao, z.mol.nao))
        pair = np.zeros((3, 3, z.mol.nao, z.mol.nao))
        same = np.zeros((3, 3, z.mol.nao))
        for i, terms in enumerate(_TERMS[:10]):
            w = weights[:, i, None]
            for a, b, c in terms:
                left = ao[_FIRST[a]]
                right = c*w*ao[b]
                first -= left.transpose(0, 2, 1) @ right
                pair += (left.transpose(0, 2, 1)[:, None] @ (c*w*ao[_FIRST[b]]))
                same += np.einsum('xygi,gi->xyi', ao[_SECOND[a]], right @ self.dm)
        n, axes = z.n, np.arange(3)
        h = result[:n, :n].reshape(n//3, 3, n//3, 3)
        diag = np.arange(n//3)
        h[diag, :, diag] += 2.*np.add.reduceat(same, z.start, axis=-1).transpose(2, 0, 1)
        pair = np.add.reduceat(np.add.reduceat(pair*self.dm, z.start, axis=-1), z.start, axis=-2)
        h += 2.*pair.transpose(2, 0, 3, 1)
        # first is a derivative on the bra only. Moving the ket adds
        # the transposed term, including when both AOs belong to one atom.
        owner = np.repeat(np.arange(n//3), np.diff(np.r_[z.start, z.mol.nao]))
        for i, j in ((z.i, z.j), (z.j, z.i)):
            loc = 3*owner[i]+axes[:, None], n+np.arange(len(i))
            change = first[:, i, j]
            result[loc] += change
            result[loc[::-1]] += change

    def jet(self, xyz):
        """Reference level values for the bordered projection system."""
        rho = self.values[:, :1]
        g = -self.values[:, 1:4]/rho
        h = g[:, :, None]*g[:, None, :]-self.values[:, _SECOND[0]]/rho[:, :, None]
        return -np.log(rho[:, 0]/self.rho0), g, h

    def projected(self, r, shape):
        """Taylor coefficients at a moving point, in local coordinates."""
        n, m = r[0].d.shape
        rows = np.arange(n)
        offset = 4+20*(rows % ((m-4)//20))
        dr = np.stack([v.d for v in r], axis=1)
        d2r = np.stack([v.h for v in r], axis=1)

        def density(i):
            grad = self.values[:, _FIRST[i]]
            d = np.einsum('gi,gij->gj', grad, dr)
            d[rows, offset+i] += 1.
            h = np.einsum('gi,gijk->gjk', grad, d2r)
            h += dr.transpose(0, 2, 1) @ self.values[:, _SECOND[i]] @ dr
            # d(rho_x) dr and its transpose.
            for x in range(3):
                col = offset+_FIRST[i, x]
                h[rows, col, :] += dr[:, x]
                h[rows, :, col] += dr[:, x]
            return _Jet(self.values[:, i], d, h)

        rho = density(0)
        inv = -rho**-1
        g = [density(i)*inv for i in range(1, 4)]
        if not shape:
            return np.log(self.rho0)-rho.log(), g
        h = [[None]*3 for _ in range(3)]
        for i in range(3):
            for j in range(i+1):
                h[i][j] = h[j][i] = g[i]*g[j]+density(_SECOND[0, i, j])*inv
        return g, h


def _field(level, r, shape=False):
    return level.projected(r, shape)


# Adjoint names used by drop.Surface, and corresponding entries on the surface.
_NAMES = {'coords': 'grid_coords', 'normals': 'norm_vec', 'area': 'area',
          'exponent': 'charge_exp', 'switch': 'switch_fun', 'curvature': 'mean_curvature'}


def weights(surface, *terms):
    """Combine energy derivatives before differentiating the projection."""
    fields = {name: np.zeros_like(surface[key]) for name, key in _NAMES.items()}
    for coefficients in terms:
        for k, value in coefficients.items():
            if k not in fields:
                raise ValueError(f'unknown surface derivative {k}')
            if value is None:
                continue
            x = host(value)
            if x.shape != fields[k].shape or x.dtype.kind == 'c' or not np.isfinite(x).all():
                raise ValueError(f'invalid isodensity weight for {k}')
            fields[k] += x
    return fields


def _geometry(density, idx, state, switch, w0, ng):
    """Contour coordinates, normals, area, Gaussian width, switch and mean curvature."""
    rows = idx.ravel()
    k = idx.shape[1]
    br = state['branches']
    m = 4+20*k
    shape = len(rows), m
    eye = np.eye(m)

    def variable(y, i):
        return _Jet(y, np.broadcast_to(eye[i], shape), np.zeros(shape+(m,)))

    a = [variable(y, i) for i, y in enumerate(br['a'][rows].T)]
    f = variable(np.repeat(switch.v, k), 3)
    return projected(density, idx, state, a, f, w0, ng, _field)


def projected(level, idx, state, a, f, w0, ng, field):
    """Complete surface observables for one batch of projection families."""
    rows, k = idx.ravel(), idx.shape[1]
    br, scheme = state['branches'], state['scheme']
    xyz = br['r'][rows]
    for i in range(k):
        for j in range(i):
            if np.min(np.linalg.norm(xyz[i::k]-xyz[j::k], axis=1)) < 2.e-5:
                raise ValueError('coalescing DROP branches')
    r = projection._project(level, xyz, br['lam'][rows], a, field)
    normal, phi, jac, gate, curvature = projection._geometry(
        level, a, r, br['u'][rows], scheme, field, curvature=True)
    gate = projection._pruned_gate(jac, gate, state, rows, w0[br['anchor'][rows]])
    share = projection._shares(phi, gate, k, scheme)
    width_area = jac*w0[br['anchor'][rows]]
    if 'tau' in scheme:
        width_area *= share
    else:
        f *= share
    area = width_area*f
    cutoff = state['pruning'].threshold(br['radius'][rows])
    _near_cutoff(area.v, cutoff)
    keep = state['kept'][rows]
    if not np.array_equal(keep, area.v > cutoff):
        raise ValueError('inconsistent isodensity branch screening')
    if 'window' in scheme and k > 1 and np.any((~keep) & (gate.v > 0.)):
        raise ValueError('a pruned DROP branch affects another composited weight')
    xi = drop.XI[ng]*width_area[keep]**-.5
    return dict(coords=[x[keep] for x in r], normals=[x[keep] for x in normal],
                area=area[keep], exponent=xi, switch=f[keep], curvature=curvature[keep])


def _block(s, idx, dm, fields, response, w0, widths, global_ids):
    z, state = response.z, s._state
    br = state['branches']
    rows = idx.ravel()
    k, count = idx.shape[1], len(idx)
    m = 4+20*k
    keep = state['kept'][rows]
    if not keep.any():
        return
    first = idx[:, 0]
    owner = br['owner'][first]
    a = [projection._coordinate(x, owner, i, z.n) for i, x in enumerate(br['a'][first].T)]
    switch = projection._switch(s._level, a, owner, widths[br['anchor'][first]])
    density = Density(s._level, br['r'][rows], z, dm)
    local = _geometry(density, idx, state, switch, w0, s['ng'])
    # Transform from the 4+20*k local variables of each k-branch anchor.
    t = np.zeros((count, m, z.size))
    t[:, :3, :z.n] = np.stack([x.d for x in a], axis=1)
    t[:, 3, :z.n] = switch.d
    t[:, 4:] = density.first.reshape(count, 20*k, z.size)
    families = np.repeat(np.arange(count), k)[keep]
    ids = global_ids[rows[keep]]
    h = np.zeros((len(ids), m, m))
    gradient = np.zeros((len(ids), m))
    j = response.jacobian
    for name, key in _NAMES.items():
        quantities = local[name]
        refs, sources, target = s[key], fields[name], j[name]
        if isinstance(quantities, _Jet):
            quantities = [quantities]
            refs, sources, target = refs[:, None], sources[:, None], target[:, None]
        for col, u in enumerate(quantities):
            if not np.allclose(u.v, refs[ids, col], atol=2.e-10, rtol=2.e-8):
                raise ValueError(f'inconsistent isodensity projection for {key}')
            w = sources[ids, col]
            gradient += u.d*w[:, None]
            h += u.h*w[:, None, None]
            target[ids, col] = np.einsum('gi,gij->gj', u.d, t[families])

    # Sum adjoints over all retained branches of an anchor, including
    # cross terms with any closed branches still present in the softmax.
    g = np.zeros((count, m))
    gh = np.zeros((count, m, m))
    np.add.at(g, families, gradient)
    np.add.at(gh, families, h)
    response.gradient += np.einsum('gi,gij->j', g, t)
    response.hessian += t.reshape(-1, z.size).T @ (gh @ t).reshape(-1, z.size)
    density.second(g[:, 4:].reshape(-1, 20), response.hessian)
    response.hessian[:z.n, :z.n] += np.einsum('g,gij->ij', g[:, 3], switch.h)


class SurfaceResponse:
    """First derivative of every surface variable and weighted second derivative."""

    def __init__(self, surface, fields, max_memory):
        if not isinstance(surface, drop.Surface) or type(surface._level) is not isodensity.Isodensity:
            raise TypeError('expected a projected isodensity surface')
        st, level = surface._state, surface._level
        if not np.array_equal(level.centers, level.mol.atom_coords()):
            raise ValueError('stale isodensity surface geometry')
        if not np.isfinite(max_memory) or max_memory <= 0.:
            raise ValueError('max_memory must be positive and finite')
        surface._check_pruning()
        w0, xi0, active = projection._anchors(level, surface['ng'], st['pruning'])
        br = st['branches']
        present = np.union1d(br['anchor'], st['closed_anchors'])
        if not np.array_equal(present, active):
            raise ValueError('missing stationary isodensity projection, check the reference anchors')
        self.z = z = Coordinates(level.mol)
        self.surface = surface
        ids = np.cumsum(st['kept'])-1
        n = len(ids)
        size = z.size
        self.branches = n
        self.anchors = len(np.unique(br['anchor']))
        self.points = len(surface['area'])
        room = int(max_memory*1.e6/8)-14*self.points*size-6*size**2
        if room <= 0:
            raise MemoryError('isodensity response exceeds max_memory')
        self.gradient, self.hessian = np.zeros(size), np.zeros((size, size))
        self.jacobian = {key: np.zeros(y.shape+(size,)) for key, y in fields.items()}
        dm = host(level.dm)
        for idx, _, _ in st['shares']:
            k = idx.shape[1]
            # Block whole families. No ng by n_pair by n_pair arrays.
            words = 136*(4+20*k)**2+120*level.mol.nao+80*size+28*z.n**2
            step = int(min(32_000_000, room//2)//(k*words))
            if step < 1:
                raise MemoryError('max_memory too small for one isodensity anchor family')
            for start in range(0, len(idx), step):
                _block(surface, idx[start:start+step], dm, fields, self, w0, xi0, ids)
        if any(not np.isfinite(y).all() for y in self.jacobian.values()):
            raise ValueError('nonfinite isodensity surface derivatives')

    def info(self):
        return dict(points=self.points, branches=self.branches, anchors=self.anchors,
                    multiple=self.branches-self.anchors)

    def volume(self):
        """First and second terms from the explicit factors in A n.(r-Rmean)/3.

        Add these to the weighted derivatives using surface.volume_terms().
        """
        z, s, jac = self.z, self.surface, self.jacobian
        r = s['grid_coords']-s['atom_coords'].mean(axis=0)
        dn, da = jac['normals'], jac['area']
        dr = jac['coords'].copy()
        dr[:, :, :z.n] -= np.tile(np.eye(3), z.mol.natm)/z.mol.natm
        distance1 = np.einsum('gxi,gx->gi', dr, s['norm_vec'])+np.einsum('gxi,gx->gi', dn, r)
        mixed = da.T @ distance1
        mixed += (dr*s['area'][:, None, None]).reshape(-1, z.size).T @ dn.reshape(-1, z.size)
        center = np.zeros(z.size)
        center[:z.n] = np.tile(s.volume_terms()['coords'].sum(axis=0), z.mol.natm)/z.mol.natm
        return -center, (mixed+mixed.T)/3.
