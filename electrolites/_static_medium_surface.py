"""Full surface Jacobians and weighted second derivatives for fixed radii.

Surface coordinates have no density response here. The joint (X, P)
coordinates also carry the *explicit* AO dependence of the solute fields.
"""
import numpy as np

from . import _isodensity_surface as contour
from . import _pressure_drop as projection
from . import drop, moist, pressure
from ._pressure_hessian import _check_spheres, _sphere_block


def compatible_static(solvent, load):
    if getattr(solvent, 'esp', None) == 'ri':
        raise NotImplementedError('MOIST ESP ri supports first nuclear derivatives, not Hessians')
    if (not isinstance(solvent, moist._Continuum) or solvent.follows_density
            or solvent.surface_discretization_method not in ('DROP', 'CFC-DROP', 'ISWIG', 'SWIG')
            or solvent.radii is not None or solvent.frozen
            or not solvent.equilibrium_solvation or callable(solvent.nonelectrostatic)):
        raise NotImplementedError('equilibrium MOIST with fixed radii and native terms required')
    if load is not None:
        if (not isinstance(load, pressure.Pressure) or load.follows_density
                or load.surface_discretization_method.upper() != solvent.surface_discretization_method):
            raise NotImplementedError('MOIST and pressure must use the same fixed-radius cavity')
        if load.mol is not solvent.mol:
            raise ValueError('MOIST and pressure require the same molecule')


class StaticResponse(contour.SurfaceResponse):
    """SvdW and CFC projections or switched spherical quadrature at fixed radii."""

    def __init__(self, mol, surface, fields, max_memory, *, compact=False):
        if compact:
            from ._static_medium_response import Nuclear
            self.z = Nuclear(mol)
        else:
            self.z = contour.Coordinates(mol)
        self.surface = surface
        self.points = len(surface['area'])
        size = self.z.size
        room = int(max_memory*1.e6/8)-14*self.points*size-6*size**2
        if room <= 0:
            raise MemoryError('static surface response exceeds max_memory')
        self.gradient, self.hessian = np.zeros(size), np.zeros((size, size))
        self.jacobian = {key: np.zeros(y.shape+(size,)) for key, y in fields.items()}
        if type(surface) is drop.Spheres:
            self._spheres(fields, room)
        elif type(surface) is drop.Surface and type(surface._level) in (drop.SvdW, drop.CFC):
            self._projections(fields, room)
        else:
            raise TypeError('expected fixed-radius DROP or switched spheres')
        if any(not np.isfinite(y).all() for y in self.jacobian.values()):
            raise ValueError('nonfinite static surface derivatives')

    def _spheres(self, fields, room):
        s, n = self.surface, self.z.n
        _check_spheres(s)
        self.branches = self.anchors = self.points
        step = int(min(32_000_000, room//2)//(5*n**2+20*n))
        if step < 1:
            raise MemoryError('max_memory too small for one sphere point')
        for atom, (start, stop) in enumerate(s['gslice_by_atom']):
            for i in range(start, stop, step):
                ids = np.arange(i, min(i+step, stop))
                b = _sphere_block(s, ids, atom)
                base = s['geometric_area'][ids]
                self.jacobian['coords'][ids, :, :n] = b.c1
                self.jacobian['area'][ids, :n] = b.a1
                self.jacobian['switch'][ids, :n] = b.a1/base[:, None]
                weight = fields['area'][ids]+fields['switch'][ids]/base
                self.gradient[:n] += np.einsum('gi,gij->j', fields['coords'][ids], b.c1)
                self.gradient[:n] += weight @ b.a1
                self.hessian[:n, :n] += np.einsum('g,gij->ij', weight, b.a2)

    def _projections(self, fields, room):
        s, n = self.surface, self.z.n
        st, level = s._state, s._level
        s._check_pruning()
        w0, xi, active = projection._anchors(level, s['ng'], st['pruning'])
        br = st['branches']
        if not np.array_equal(np.union1d(br['anchor'], st['closed_anchors']), active):
            raise ValueError('missing stationary DROP projection, check the reference anchors')
        self.branches, self.anchors = len(br['anchor']), len(np.unique(br['anchor']))
        positions = np.cumsum(st['kept'])-1
        for idx, _, _ in st['shares']:
            step = int(min(32_000_000, room//2)//(idx.shape[1]*240*(1+n+n*n)))
            if step < 1:
                raise MemoryError('max_memory too small for one DROP anchor family')
            for start in range(0, len(idx), step):
                group = idx[start:start+step]
                rows = group.ravel()
                keep = st['kept'][rows]
                if not keep.any():
                    continue
                atoms = br['owner'][rows]
                a = [projection._coordinate(x, atoms, i, n) for i, x in enumerate(br['a'][rows].T)]
                f = projection._switch(level, a, atoms, xi[br['anchor'][rows]])
                local = contour.projected(level, group, st, a, f, w0, s['ng'], projection._level)
                ids = positions[rows[keep]]
                for name, key in contour._NAMES.items():
                    values = local[name]
                    refs, weights, target = s[key], fields[name], self.jacobian[name]
                    if isinstance(values, projection._Jet):
                        values = [values]
                        refs, weights, target = refs[:, None], weights[:, None], target[:, None]
                    for col, u in enumerate(values):
                        if not np.allclose(u.v, refs[ids, col], atol=2.e-10, rtol=2.e-8):
                            raise ValueError(f'inconsistent DROP projection for {key}')
                        target[ids, col, :n] = u.d
                        self.gradient[:n] += weights[ids, col] @ u.d
                        self.hessian[:n, :n] += np.einsum('g,gij->ij', weights[ids, col], u.h)
