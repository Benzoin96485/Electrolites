"""Real-space valence fields in the original coordinate frame of a native GFN SCF."""
from numbers import Real

import numpy as np
from pyscf.tools.cubegen import Cube

from .xtb import _integer, _positive


FIELDS = ('density', 'alpha', 'beta', 'spin', 'fod')


def _state(mf, field, thermal):
    mf._check()
    if field not in FIELDS:
        raise ValueError(f'choose a GFN field from {FIELDS}')
    if not isinstance(thermal, bool):
        raise ValueError('thermal must be a bool')
    if field == 'fod':
        fod = mf.thermal_response().d_fod if thermal else mf.fod_analysis()
        if fod is None:
            raise ValueError('unresolved FOD occupation boundary for the temperature derivative')
        dm = fod.dm_fod
    else:
        a, b = mf.thermal_response().d_density if thermal else mf.make_rdm1(spin_resolved=True)
        dm = {'density': a+b, 'spin': a-b, 'alpha': a, 'beta': b}[field]
    # The internal molecule is centered for multipole integrals. The
    # input molecule need not even have the same number of basis functions.
    mol = mf.basis.mol.set_geom_(mf.xyz, unit='bohr', symmetry=False, inplace=False)
    return mol, dm


def _blocks(mf, mol, dm, n, points, block_size):
    block_size = _integer('block_size', block_size, 1)
    result = np.empty(n)
    if mf.device.type == 'cuda':
        import cupy as cp
        from .cubegen_gpu import _ao
        index = mf._model.s.device.index
        with cp.cuda.Device(index):
            d = cp.asarray(dm)
            for i in range(0, n, block_size):
                s = slice(i, min(n, i+block_size))
                ao = _ao(mol, points(s))
                result[s] = cp.asnumpy(((ao@d)*ao).sum(axis=1))
    else:
        for i in range(0, n, block_size):
            s = slice(i, min(n, i+block_size))
            ao = mol.eval_gto('GTOval_sph', points(s))
            result[s] = np.einsum('ij,ij->i', ao@dm, ao)
    return result


def evaluate(mf, coords, field='density', *, thermal=False, block_size=32768):
    """Return a valence density at an (n, 3) array of points in bohr.

    Fields are density, spin (alpha minus beta), alpha, beta and fod.
    Units are e/bohr³. thermal=True requests their derivatives per
    kelvin of electronic temperature at fixed geometry and spin counts.
    """
    coords = np.asarray(coords)
    if (coords.ndim != 2 or coords.shape[1] != 3 or coords.dtype.kind not in 'fiu'
            or not np.isfinite(coords).all()):
        raise ValueError('coords must be a finite (n, 3) real array in bohr')
    xyz = np.ascontiguousarray(coords, dtype=float)
    mol, dm = _state(mf, field, thermal)
    return _blocks(mf, mol, dm, len(xyz), xyz.__getitem__, block_size)


def _vector(name, value):
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a finite real 3-vector in bohr')
    return a.astype(float)


def _write(outfile, mf, field, thermal, origin, step, values):
    # PySCF's default writer puts zero in the charge column. Native GFN
    # cube headers carry the effective valence core charge separately
    # from the atomic number. Keep extra digits for the thermal fields.
    core = np.bincount(mf.basis.atom, mf.basis.refs, minlength=len(mf.z))
    units = 'e/bohr^3/K' if thermal else 'e/bohr^3'
    label = 'electronic temperature derivative of ' if thermal else ''
    with open(outfile, 'w') as stream:
        stream.write(f'GFN{mf.gfn} {label}{field} ({units})\n')
        stream.write('Valence basis with effective core charges. Coordinates in bohr.\n')
        stream.write('%5d %17.10f %17.10f %17.10f\n' % (len(core), *origin))
        for n, axis in zip(values.shape, np.diag(step)):
            stream.write('%5d %17.10f %17.10f %17.10f\n' % (n, *axis))
        for z, charge, xyz in zip(mf.z, core, mf.xyz):
            stream.write('%5d %13.7f %17.10f %17.10f %17.10f\n' % (z, charge, *xyz))
        for row in values.reshape(-1, values.shape[-1]):
            for i in range(0, len(row), 6):
                chunk = row[i:i+6]
                stream.write(''.join(f' {v:.11E}' for v in chunk)+'\n')


def cube(mf, outfile, field='density', *, thermal=False, nx=80, ny=80, nz=80,
         margin=7., origin=None, extent=None, resolution=None, block_size=32768):
    """Write and return a rectangular valence-density cube in input coordinates.

    Lengths are in bohr. The PySCF molecular grid includes both endpoints.
    origin and extent set the lower corner and three box lengths. The
    default box adds 7 bohr around each coordinate range as in orca_plot.
    resolution overrides nx, ny, nz using PySCF's grid-count convention.
    """
    shape = tuple(_integer(k, x, 2) for k, x in zip(('nx', 'ny', 'nz'), (nx, ny, nz)))
    if (isinstance(margin, bool) or not isinstance(margin, Real)
            or not np.isfinite(margin) or margin < 0):
        raise ValueError('margin must be finite and nonnegative')
    if resolution is not None:
        resolution = _positive('resolution', resolution)
    if origin is not None:
        origin = _vector('origin', origin)
    if extent is not None:
        extent = _vector('extent', extent)
    mol, dm = _state(mf, field, thermal)
    if extent is None:
        extent = np.ptp(mf.xyz, axis=0)+2*margin
    if np.min(extent) <= 0:
        raise ValueError('extent must be positive on all axes')
    if resolution is not None and np.min(extent) <= resolution:
        raise ValueError('resolution must give at least two points per axis')
    box = Cube(mol, *shape, resolution=resolution, margin=margin, origin=origin, extent=extent)
    shape = (box.nx, box.ny, box.nz)
    step = np.diag(box.box)/(np.array(shape)-1)

    def points(s):
        ijk = np.array(np.unravel_index(np.arange(s.start, s.stop), shape)).T
        return np.ascontiguousarray(box.boxorig+ijk*step)

    values = _blocks(mf, mol, dm, box.get_ngrids(), points, block_size).reshape(shape)
    _write(outfile, mf, field, thermal, box.boxorig, step, values)
    return values
