"""Per-instance Gaussian charge widths for point-potential C-PCM."""
from numbers import Real

import numpy as np
from pyscf.dft.gen_grid import MakeAngularGrid
from pyscf.solvent import pcm

# Gregersen & York, J. Phys. Chem. B 109, 536 (2005), Table 1.
# At 590 and 770 this differs even from the rounded JCP Table II.
_JPCB = {14: 4.865, 26: 4.855, 50: 4.893, 110: 4.901, 194: 4.903, 302: 4.905,
         434: 4.906, 590: 4.905, 770: 4.899, 974: 4.907, 1202: 4.907}


def scale(table, n, cutoff):
    """Validate parameters before allocating an instance's surface."""
    if not isinstance(table, str) or table not in ('jcp2005', 'jpcb2005'):
        raise ValueError('width_table must be jcp2005 or jpcb2005')
    if cutoff is not None and (not isinstance(cutoff, Real) or isinstance(cutoff, bool)
                               or not 0 < cutoff < 1):
        raise ValueError('switch_cutoff must be None or strictly between zero and one')
    values = _JPCB if table == 'jpcb2005' else pcm.XI
    if n not in values:
        raise ValueError(f'{n} Lebedev points absent from {table}')
    return values[n]


def _surface(obj, n, xp):
    """Assemble the angular grid and weights before screening.

    Changing xi can expose previously screened points in ISWIG. Generate
    the entire sphere and evaluate all pair switches with the same xi
    that enters the Gaussian interaction and its derivatives.
    """
    if xp is np:
        from scipy.special import erf
    else:
        from cupyx.scipy.special import erf
    coefficient = scale(obj.width_table, n, obj.switch_cutoff)
    mol = obj.mol
    radii = obj.radii_table
    if radii is None:
        radii = obj.vdw_scale * pcm.modified_Bondi + obj._probe_bohr()
    raw = xp.asarray(radii)
    charges = mol.atom_charges()
    if raw.ndim != 1 or raw.size <= max(charges) or raw.dtype.kind not in 'fui':
        raise ValueError('radii_table must contain a radius for every element in the molecule')
    r = raw[xp.asarray(charges)].astype(xp.float64)
    if not bool(xp.all(xp.isfinite(r) & (r > 0))):
        raise ValueError('expected positive finite cavity radii')
    centers = xp.asarray(mol.atom_coords())
    angular = xp.asarray(MakeAngularGrid(n))
    dirs, weights = angular[:, :3], 4*np.pi*angular[:, 3]
    surface = dict(ng=n, gslice_by_atom=[], atom_coords=centers)
    iswig = obj.surface_discretization_method.upper() == 'ISWIG'
    if iswig:
        surface['R_J'] = r
    else:
        sw = r * np.sqrt(14./n)
        inner = r - sw*(.5 + np.sqrt(n/14.) - np.sqrt(n/14.-1./28.))
        surface.update(R_sw_J=sw, R_in_J=inner)
    blocks, start = [], 0
    for i in range(mol.natm):
        coords = centers[i] + r[i]*dirs
        xi = coefficient / (r[i]*xp.sqrt(weights))
        distance = xp.linalg.norm(coords[:, None, :]-centers, axis=-1)
        if iswig:
            factors = 1.-.5*(erf(xi[:, None]*(r-distance)) + erf(xi[:, None]*(r+distance)))
            factors[factors < 1.e-8] = 0.
        else:
            t = xp.minimum((distance-inner)/sw, 1.)
            t[t < 1.e-8] = 0.
            factors = t**3*(10.+t*(6.*t-15.))
        factors[:, i] = 1.
        switch = xp.prod(factors, axis=1)
        keep = (weights*switch > (1.e-16 if xp is np else 1.e-12)
                if obj.switch_cutoff is None else switch >= obj.switch_cutoff)
        ids = xp.flatnonzero(keep)
        blocks.append((coords[ids], dirs[ids], weights[ids], xi[ids],
                       switch[ids], xp.broadcast_to(r[i], (ids.size,))))
        stop = start + ids.size
        surface['gslice_by_atom'].append([start, stop])
        start = stop
    if not start:
        raise ValueError('switch_cutoff screened the whole cavity')
    keys = ('grid_coords', 'norm_vec', 'weights', 'charge_exp', 'switch_fun', 'R_vdw')
    surface.update({k: xp.concatenate(block) for k, block in zip(keys, zip(*blocks), strict=True)})
    surface['area'] = surface['weights']*surface['R_vdw']**2*surface['switch_fun']
    return surface


def build(obj, n, gpu):
    """Form only the C-PCM matrices needed by the point solute model."""
    factor = 1.-1./obj.eps
    if gpu:
        import cupy as cp
        from cupyx.scipy.linalg import lu_factor
        from gpu4pyscf.gto import int3c1e
        from gpu4pyscf.solvent import pcm as device_pcm
        surface = _surface(obj, n, cp)
        _, matrix = device_pcm.get_D_S(surface, with_S=True, with_D=False)
        lu, pivot = lu_factor(matrix, overwrite_a=True, check_finite=False)
        cache = dict(K_LU=lu, K_LU_pivot=pivot, f_epsilon=factor)
        obj.intopt = int3c1e.VHFOpt(obj.mol)
        obj.intopt.build(1.e-14)
    else:
        surface = _surface(obj, n, np)
        d, k = pcm.get_D_S(surface, with_S=True, with_D=True)
        cache = dict(K=k, S=k, D=d, A=surface['area'], R=-factor*np.eye(len(k)),
                     f_epsilon=factor)
    obj.surface = surface
    obj._intermediates = cache
