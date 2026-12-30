"""Conductor cavity for 24a. The point selection precedes the SCF solve."""
from pathlib import Path

import numpy as np
from pyscf import lib
from pyscf.data import nist
from pyscf.dft.gen_grid import LEBEDEV_ORDER

from . import drop, moist

# ORCA 7.0.0, generated %cpcm/COSMORSCalc deck. Nominally 0.01 Angstrom^2.
AREA_CUTOFF = .035700 * nist.BOHR**2
_GRIDS = (50, 110, 194, 302, 434, 590, 770, 974, 1202)


def read(path):
    """Read the corrected neutral COSMORSCalc format emitted by ORCA 7.0.0."""
    text = Path(path).read_text()
    if '\n#COSMO_corrected\n' not in text:
        raise ValueError('the ORCA screening charges must have an outlying charge correction')
    try:
        header, body = text.split('\n#COSMO\n')
        body, corrected = body.split('\n#COSMO_corrected\n')
        info, charges = corrected.split('C-PCM corrected charges:')
        energy = float(header.split('FINAL SINGLE POINT ENERGY')[1].split()[0])
        fields = {label.strip(): value.strip() for line in body.splitlines() if '#' in line
                  for value, label in [line.split('#', 1)]}
        count = int(fields['Number of atoms'])
        size = int(fields['Number of surface points'])
        volume = float(fields['Volume'])
        area = float(fields['Area'])
        uncorrected = float(fields['CPCM dielectric energy'])
        correction = float(info.split('Corrected dielectric energy')[1].split('=')[1].split()[0])
        total = float(info.split('Total C-PCM charge')[1].split('=')[1].split()[0])
        atoms = body.split('ATOMIC NUMBER')[1].splitlines()[2:][:count]
        points = body.split('G_width')[1].splitlines()[1:][:size]
        atoms = np.loadtxt(atoms, ndmin=2)
        points = np.loadtxt(points, ndmin=2)
        charges = np.asarray(charges.split(), dtype=float)
    except (ValueError, IndexError, KeyError) as exc:
        raise ValueError('invalid ORCA 7 .orcacosmo file') from exc
    if (count <= 0 or size <= 0 or atoms.shape != (count, 5) or points.shape != (size, 10)
            or charges.shape != (size,) or np.any(atoms[:, 3] <= 0.)
            or any(not np.isfinite(v).all() for v in (atoms, points, charges,
                   [volume, area, energy, correction, uncorrected, total]))
            or not np.all(atoms[:, 4] == np.floor(atoms[:, 4]))
            or not np.all(points[:, 9] == np.floor(points[:, 9]))
            or np.any((points[:, 9] < 0) | (points[:, 9] >= count))
            or abs(points[:, 3].sum()-area) > (size+1)*5.1e-10):
        raise ValueError('inconsistent ORCA 7 surface data')
    if abs(total) > 1e-7 or abs(charges.sum()-total) > (size+1)*5.1e-10:
        raise ValueError('expected corrected charges of a neutral molecule')
    # The generated files contain atom-centred spherical segments in bohr.
    owner = points[:, 9].astype(int)
    normals = (points[:, :3]-atoms[owner, :3])/atoms[owner, 3:4]
    if np.max(abs(np.linalg.norm(normals, axis=1)-1.)) > 1e-7:
        raise ValueError('expected a spherical ORCA 7 conductor surface')
    return atoms, points, normals, charges, volume, energy+correction-uncorrected


def _surface(mol, radii, points, cutoff, width_table):
    """Take the requested sphere of each atom in the presence of all neighbours."""
    centers = mol.atom_coords()
    if points is None:
        target = 5.*4.*np.pi*(radii*nist.BOHR)**2
        points = [min(_GRIDS, key=lambda n: abs(n-size)) for size in target]
    else:
        points = [points]*len(radii)

    fields = ('grid_coords', 'norm_vec', 'area', 'geometric_area', 'switch_fun',
              'charge_exp', 'R_vdw', 'weights', 'mean_curvature')
    blocks = [None]*len(radii)
    # A point's switch depends on neighbouring radii but not on their meshes.
    # Reuse the checked iSwiG construction once per distinct Lebedev grid.
    for n in set(points):
        mesh = drop.spheres(centers, radii, n, width_table=width_table)
        for i, (lo, hi) in enumerate(mesh['gslice_by_atom']):
            if points[i] == n:
                keep = mesh['area'][lo:hi] >= cutoff/nist.BOHR**2
                blocks[i] = [mesh[key][lo:hi][keep] for key in fields]
    ends = np.cumsum([0]+[len(b[0]) for b in blocks])
    if not ends[-1]:
        raise ValueError('the COSMO-RS area cutoff removed the entire cavity')
    return drop.Spheres(ng=tuple(points), atom_coords=centers, R_J=radii, method='ISWIG',
                        gslice_by_atom=np.column_stack((ends[:-1], ends[1:])).tolist(),
                        **{k: np.concatenate(v) for k, v in zip(fields, zip(*blocks), strict=True)})


class _Conductor:
    """Specialize only the grid. MOIST supplies the CPU and GPU C-PCM operators."""
    def settings(self):
        # A regular MOIST settings dictionary would discard the per-atom
        # meshes and area cutoff when converting an existing conductor.
        raise NotImplementedError('convert the gas-phase SCF before calling cosmors.segments')

    def _make_surface(self, ng, radii):
        rad = self.radii_table[self._rs_z]
        return _surface(self.mol, rad, None if self._rs_auto else ng,
                        self._rs_cutoff, self._rs_widths)


def attach(mf, z, table, cavity, order, point_potential, area_cutoff, width_table):
    cavity = cavity.upper()
    if cavity not in ('ISWIG', 'DROP'):
        raise ValueError("COSMO-RS cavity must be 'ISWIG' or 'DROP'")
    if order is not None and (order not in LEBEDEV_ORDER or LEBEDEV_ORDER[order] not in drop.XI):
        raise ValueError('unsupported COSMO-RS Lebedev order')
    if area_cutoff is not None and (not np.isfinite(area_cutoff) or area_cutoff < 0):
        raise ValueError('the surface area cutoff must be finite and nonnegative')
    if cavity == 'DROP' and (area_cutoff is not None or width_table is not None):
        raise ValueError('custom charge widths and area pruning require iSwiG')
    out = moist.attach(mf.copy(), 'C-PCM', np.inf, cavity=cavity, radii_table=table,
                       lebedev_order=29 if order is None else order,
                       point_potential=point_potential)
    if cavity == 'ISWIG':
        solvent = out.with_solvent
        lib.set_class(solvent, (_Conductor, type(solvent)), 'Continuum')
        solvent._rs_z = np.asarray(z)
        solvent._rs_auto = order is None
        solvent._rs_cutoff = AREA_CUTOFF if area_cutoff is None else area_cutoff
        solvent._rs_widths = 'jpcb2005' if width_table is None else width_table
    return out
