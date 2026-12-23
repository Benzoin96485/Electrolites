"""Polar surface area of a van der Waals or an electron isodensity surface.

``van_der_waals`` sums the exposed parts of atomic spheres, the 3D-PSA of
ORCA.  ``isodensity`` triangulates the surface of constant SCF density.
Areas are in Angstrom^2 and volumes in Angstrom^3.
"""
import numpy as np

from pyscf.data import radii
from pyscf.data.elements import charge as element_charge, is_ghost_atom
from pyscf.solvent import pcm

from ._population import host, spin_dm

__all__ = ['polar_atoms', 'van_der_waals', 'isodensity', 'surface_mesh']

LEBEDEV = (50, 110, 194, 302, 434, 590, 770, 974, 1202, 2030, 3074, 5810)
MAX_POINTS = 40_000_000


def _charges(mol):
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('molecules only')
    if any(is_ghost_atom(mol.atom_symbol(k)) for k in range(mol.natm)):
        raise NotImplementedError('ghost atoms have no surface')
    return np.array([element_charge(mol.atom_symbol(k)) for k in range(mol.natm)])


def polar_atoms(mol, *, elements=(), atoms=(), bond_scale=1.3):
    """Indices of N, O and the hydrogen atoms attached to them.

    ``elements`` (atomic numbers, e.g. 15 and 16) and ``atoms`` (indices)
    are added; hydrogen atoms attached to those are not.  Hydrogen is
    attached to N or O closer than ``bond_scale`` times the sum of the
    covalent radii.
    """
    z = _charges(mol)
    atoms = [int(k) for k in atoms]
    if any(not 0 <= k < mol.natm for k in atoms):
        raise ValueError('atom index out of range')
    x = mol.atom_coords()
    base = np.isin(z, (7, 8))
    out = base | np.isin(z, [int(k) for k in elements])
    out[atoms] = True
    r = np.linalg.norm(x[:, None]-x[None], axis=2)
    cov = radii.COVALENT[z]
    bonded = r < bond_scale*(cov[:, None]+cov[None])
    out |= (z == 1) & (bonded & base[None]).any(axis=1)
    return np.flatnonzero(out)


def _radii(element_radii=None):
    """Bondi radii by atomic number (Bohr), 1.1 Angstrom for hydrogen."""
    r = np.array(pcm.modified_Bondi, dtype=float)
    for z, value in (element_radii or {}).items():
        r[z] = value/radii.BOHR
    return r


def _atom_radii(z, element_radii):
    r = _radii(element_radii)[z]
    if not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError('radii must be positive')
    return r


def _summary(area, polar, natm):
    mask = np.zeros(natm, dtype=bool)
    mask[polar] = True
    return dict(area=float(area.sum()), polar_area=float(area[mask].sum()),
                nonpolar_area=float(area[~mask].sum()), atom_area=area, polar_atoms=polar)


def van_der_waals(mol, *, polar=None, scale=1., element_radii=None, density=5., npoints=None):
    """Exposed area of atomic spheres of radius ``scale`` times Bondi.

    The spheres carry Lebedev points with the switching-Gaussian weights of
    the C-PCM cavity (PySCF ``gen_surface``).  Each sphere uses the grid
    size nearest to ``density`` points per Angstrom^2, as ORCA does, or
    ``npoints`` points.  A larger ``npoints`` converges to the hard-sphere
    area.  ``element_radii`` maps atomic numbers to radii in Angstrom.
    """
    z = _charges(mol)
    polar = polar_atoms(mol) if polar is None else np.asarray(polar, dtype=int)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be positive')
    if npoints is not None and npoints not in LEBEDEV:
        raise ValueError(f'npoints must be one of {LEBEDEV}')
    if not np.isfinite(density) or density <= 0:
        raise ValueError('density must be positive')
    want = density*4*np.pi*(_atom_radii(z, element_radii)*scale*radii.BOHR)**2
    grids = np.array([npoints or min(LEBEDEV, key=lambda n: abs(n-k)) for k in want])
    area = np.empty(mol.natm)
    for ng in np.unique(grids):
        surface = pcm.gen_surface(mol, ng=int(ng), rad=_radii(element_radii)*scale,
                                  surface_discretization_method='ISWIG')
        for k in np.flatnonzero(grids == ng):
            area[k] = surface['area'][slice(*surface['gslice_by_atom'][k])].sum()
    return _summary(area*radii.BOHR**2, polar, mol.natm)


# ------------------------------------------------------- marching tetrahedra
# Six tetrahedra around the main diagonal of a cube (corner = 4x + 2y + z).
_TETS = np.array([[0, 4, 6, 7], [0, 6, 2, 7], [0, 2, 3, 7],
                  [0, 3, 1, 7], [0, 1, 5, 7], [0, 5, 4, 7]])
_CORNERS = np.array([[k >> 2 & 1, k >> 1 & 1, k & 1] for k in range(8)])


def surface_mesh(values, origin, spacing):
    """Triangles of the zero level of ``values`` on a regular grid.

    ``values`` is positive inside.  Returns an array (triangles, 3, 3) with
    vertices ordered so that the normals point outside.
    """
    f = np.asarray(values)
    inside = f > 0
    if (inside[[0, -1]].any() or inside[:, [0, -1]].any() or inside[:, :, [0, -1]].any()):
        raise ValueError('the surface leaves the grid')
    count = np.zeros(np.subtract(f.shape, 1), dtype=np.int8)
    window = [np.s_[c[0]:f.shape[0]-1+c[0], c[1]:f.shape[1]-1+c[1], c[2]:f.shape[2]-1+c[2]]
              for c in _CORNERS]
    for k in window:
        count += inside[k]
    cell = np.argwhere((count > 0) & (count < 8))
    if not len(cell):
        return np.zeros((0, 3, 3))
    corner = cell[:, None]+_CORNERS[None]
    fc = f[tuple(np.moveaxis(corner, 2, 0))][:, _TETS].reshape(-1, 4)
    xc = (np.asarray(origin)+corner*spacing)[:, _TETS].reshape(-1, 4, 3)
    order = np.argsort(fc <= 0, axis=1, kind='stable')          # inside vertices first
    fc = np.take_along_axis(fc, order, 1)
    xc = np.take_along_axis(xc, order[:, :, None], 1)
    n = (fc > 0).sum(axis=1)

    def cut(k, i, j):
        t = fc[k, i]/(fc[k, i]-fc[k, j])
        return xc[k, i]+t[:, None]*(xc[k, j]-xc[k, i])
    out = []
    for m, faces in ((1, [((0, 1), (0, 2), (0, 3))]), (3, [((0, 3), (1, 3), (2, 3))]),
                     (2, [((0, 2), (0, 3), (1, 3)), ((0, 2), (1, 3), (1, 2))])):
        k = np.flatnonzero(n == m)
        away = xc[k, m:].mean(axis=1)-xc[k, :m].mean(axis=1)
        for face in faces:
            tri = np.stack([cut(k, i, j) for i, j in face], axis=1)
            normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
            flip = np.einsum('ij,ij->i', normal, away) < 0
            tri[flip] = tri[flip][:, ::-1]
            out.append(tri)
    return np.concatenate(out)


def _area_vectors(tri):
    return .5*np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])


def _owner(points, x, r):
    """Atom whose sphere is nearest: least |point - x| - r."""
    out = np.empty(len(points), dtype=int)
    for p in range(0, len(points), 100000):
        d = np.linalg.norm(points[p:p+100000, None]-x[None], axis=2)
        out[p:p+100000] = np.argmin(d-r, axis=1)
    return out


def _measure(tri, x, r):
    """Area per atom and enclosed volume of a closed mesh (Bohr)."""
    s = _area_vectors(tri)
    volume = np.einsum('ij,ij->', tri.mean(axis=1), s)/3
    corner = _owner(tri.reshape(-1, 3), x, r).reshape(-1, 3)
    mixed = (corner != corner[:, :1]).any(axis=1)
    area = np.bincount(corner[~mixed, 0], np.linalg.norm(s[~mixed], axis=1), len(x))
    # Triangles across a boundary are divided into 64 equal parts.
    part = tri[mixed]
    for _ in range(3):
        a, b, c = part[:, 0], part[:, 1], part[:, 2]
        ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
        part = np.concatenate([np.stack(t, axis=1) for t in
                               ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    if len(part):
        area += np.bincount(_owner(part.mean(axis=1), x, r),
                            np.linalg.norm(_area_vectors(part), axis=1), len(x))
    return area, volume


def _density(mol, dm, xp, coords):
    """Total density in blocks, on the device of ``dm``."""
    if xp is np:
        from pyscf.dft.numint import eval_ao
    else:
        from gpu4pyscf.dft.numint import eval_ao
    out = np.empty(len(coords))
    size = max(1000, min(40000, int(4.e8/(8*mol.nao))))
    for p in range(0, len(coords), size):
        ao = eval_ao(mol, xp.asarray(coords[p:p+size]), deriv=0)
        out[p:p+size] = host(xp.einsum('gi,gi->g', ao @ dm, ao))
    return out


def isodensity(mf, dm=None, *, isovalue=1.e-3, spacing=.25, polar=None,
               element_radii=None, margin=3., return_mesh=False):
    """Polar area, total area and volume of the surface rho(r) = isovalue.

    ``isovalue`` is in e/Bohr^3, ``spacing`` (the grid step) and ``margin``
    (box edge beyond the Bondi spheres) in Bohr.  The logarithm of the
    density is interpolated linearly in tetrahedra.  Each surface element
    belongs to the atom with the least distance minus van der Waals radius
    (``element_radii`` as in ``van_der_waals``).

    The mesh with twice the spacing gives the ``error`` entries,
    ``|A(h) - A(2h)|/3``, for quadratic convergence.  ``mesh`` holds
    the triangles in Bohr if requested.
    """
    mol = mf.mol
    z = _charges(mol)
    for value, name in ((isovalue, 'isovalue'), (spacing, 'spacing'), (margin, 'margin')):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be positive')
    polar = polar_atoms(mol) if polar is None else np.asarray(polar, dtype=int)
    r = _atom_radii(z, element_radii)
    xp, d = spin_dm(mf, dm)
    d = d[0]+d[1]
    x = mol.atom_coords()
    for _ in range(5):
        origin = (x-r[:, None]).min(axis=0)-margin
        size = (x+r[:, None]).max(axis=0)+margin-origin
        shape = 2*np.ceil(size/(2*spacing)).astype(int)+1       # even number of cells
        if np.prod(shape.astype(float)) > MAX_POINTS:
            raise ValueError(f'{np.prod(shape.astype(float)):.2g} grid points, increase spacing')
        axes = [origin[k]+spacing*np.arange(shape[k]) for k in range(3)]
        coords = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
        rho = _density(mol, d, xp, coords).reshape(shape)
        edge = max(rho[[0, -1]].max(), rho[:, [0, -1]].max(), rho[:, :, [0, -1]].max())
        if edge < isovalue:
            break
        margin *= 1.5
    else:
        raise ValueError('the density does not fall below the isovalue in the box')
    level = np.log(np.maximum(rho, 1.e-30)/isovalue)
    if not (level > 0).any():
        raise ValueError('the density is below the isovalue everywhere')
    mesh = surface_mesh(level, origin, spacing)
    area, volume = _measure(mesh, x, r)
    coarse, vcoarse = _measure(surface_mesh(level[::2, ::2, ::2], origin, 2*spacing), x, r)
    unit = radii.BOHR**2
    out = _summary(area*unit, polar, mol.natm)
    diff = _summary((area-coarse)*unit, polar, mol.natm)
    out.update(volume=volume*radii.BOHR**3, isovalue=isovalue, spacing=spacing,
               error=dict(area=abs(diff['area'])/3, polar_area=abs(diff['polar_area'])/3,
                          atom_area=abs(diff['atom_area'])/3,
                          volume=abs(volume-vcoarse)*radii.BOHR**3/3))
    if return_mesh:
        out['mesh'] = mesh
    return out
