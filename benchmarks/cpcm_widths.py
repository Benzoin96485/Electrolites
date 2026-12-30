"""C-PCM width audit. Reconstruct parameters from ORCA, then compare fixed fields."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pyscf import gto, scf
from pyscf.dft.gen_grid import LEBEDEV_ORDER, MakeAngularGrid
from scipy.special import erf
from scipy.spatial.distance import cdist

from benchmarks import scalar_cpcm_orca as wet
from electrolites import _cpcm_widths as widths
from electrolites import td_point_potential

ARCHIVE = Path(__file__).parent/'data/cpcm_widths_orca7.json'
SIZES = (14, 26, 50, 110, 194, 302, 434, 590, 770, 974, 1202)
MATCH = dict(width_table='jpcb2005', switch_cutoff=1.e-7)


def _digest():
    text = ''.join(wet.deck('dkh22', 1, n) for n in SIZES)
    return hashlib.sha256(text.encode()).hexdigest()


def collect(work, orca, save):
    """Condense all grid points with identical radius, weight and width."""
    rows = {}
    for n in SIZES:
        expected = wet.deck('dkh22', 1, n)
        path = work/f'{n}_dkh22_+1'/'calc.inp'
        if orca:
            path.parent.mkdir(parents=True)
            path.write_text(expected)
            with path.with_suffix('.out').open('w') as out:
                subprocess.run([str(orca.resolve()), path.name], cwd=path.parent,
                               stdout=out, stderr=subprocess.STDOUT, check=True)
        if path.read_text() != expected:
            raise ValueError(f'input mismatch for {path}')
        wet.ref.parse(path, expected, 'iron')
        surface, _, radii = wet._surface(path, 1, n)
        atom = surface[:, 9].astype(int)
        if not np.isin(atom, range(4)).all() or not np.array_equal(atom, surface[:, 9]):
            raise ValueError('invalid sphere index')
        values = np.c_[radii[atom], surface[:, 6], surface[:, 8]]
        distinct, counts = np.unique(values, axis=0, return_counts=True)
        rows[n] = dict(points=len(atom), groups=[[int(k), *v] for k, v in zip(counts, distinct)])
    data = dict(version='ORCA 7.0.0', inputs=_digest(),
                columns=['multiplicity', 'radius (bohr)', 'Lebedev weight', 'G_width (bohr^-1)'],
                grids=rows)
    save.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')


def scales(archive=ARCHIVE):
    data = json.loads(archive.read_text())
    if (data['version'] != 'ORCA 7.0.0' or data['inputs'] != _digest()
            or set(map(int, data['grids'])) != set(SIZES)):
        raise ValueError('wrong grid archive')
    result = {}
    for n in SIZES:
        row = data['grids'][str(n)]
        groups = np.asarray(row['groups'])
        count, radius, weight, xi = groups.T
        if (not np.isfinite(groups).all() or not (groups > 0).all()
                or count.sum() != row['points'] or not np.array_equal(count, count.astype(int))):
            raise ValueError('invalid grid data')
        zeta = xi*radius*np.sqrt(weight)
        earlier, later = (widths.scale(table, n, None) for table in ('jpcb2005', 'jcp2005'))
        result[n] = dict(points=row['points'], inferred=float(np.average(zeta, weights=count)),
                         jpcb2005=earlier, jcp2005=later, error=float(max(abs(zeta-earlier))))
    return result


def electrostatics(coords, switch, xi, potential):
    """Independent dense Gaussian matrix on a fixed set of centers."""
    a = xi**-2
    distance = cdist(coords, coords)
    k = erf(distance/np.sqrt(a[:, None]+a[None, :]))
    np.fill_diagonal(distance, 1.)
    k /= distance
    np.fill_diagonal(k, np.sqrt(2./np.pi)*xi/switch)
    charge = -np.linalg.solve(k, potential)
    return charge, .5*wet.FACTOR*(charge*potential).sum(axis=0)


def unit_sphere():
    """Born energy of a unit point charge at the center of a unit sphere.

    There are no overlapping spheres, hence no exposure or pruning effects.
    The exact energy is -f/2, where f is the dielectric scale factor.
    """
    errors = {}
    for n in SIZES:
        xyz = MakeAngularGrid(n)
        switch = v = np.ones(n)
        rel = {}
        for table in ('jcp2005', 'jpcb2005'):
            xi = widths.scale(table, n, None)/np.sqrt(4*np.pi*xyz[:, 3])
            _, energy = electrostatics(xyz[:, :3], switch, xi, v)
            rel[table] = float(energy/(-.5*wet.FACTOR)-1.)
        errors[n] = rel
    return errors


def surface(i, n=110, **options):
    """Cavity only. The molecular density and basis do not enter the audit."""
    centers = wet.ref.FE_COORDS+i*wet.ref.FE_STEP*wet.ref.FE_DIR
    mol = gto.M(atom=list(zip(wet.ref.FE_SYMBOLS, centers)), unit='Bohr', spin=5,
                basis='sto-3g', verbose=0)
    order, = [key for key, value in LEBEDEV_ORDER.items() if value == n]
    x = td_point_potential.attach(scf.UHF(mol), lebedev_order=order, **options)
    pcm = x.with_solvent
    pcm.radii_table = 1.2*wet.modified_Bondi
    pcm.radii_table[[26, 9]] = wet.RADII
    pcm.build()
    return pcm.surface


def fixed_fields(data):
    """Keep printed potentials fixed. Isolate widths and ISWIG weights."""
    if data['inputs'] != wet._digest():
        raise ValueError('mismatched FeF3 displacement archive')
    deviations = {}
    for i in wet.ref.FE_STEPS:
        geo = data[f'geo_{i}']
        native = surface(i, switch_cutoff=1.e-7)
        matched = surface(i, **MATCH)
        geometry = {}
        for label, model in [('jcp2005', native), ('jpcb2005', matched)]:
            grid = model['grid_coords']
            distance = cdist(geo[:, :3], grid)
            j = distance.argmin(axis=1)
            if (len(grid) != len(geo) or len(set(j)) != len(geo)
                    or max(distance.min(axis=1)) > 5.e-8):
                raise ValueError('cavity mismatch')
            geometry[label] = grid[j], model['switch_fun'][j], model['charge_exp'][j]
        x, f, _ = geometry['jcp2005']
        geometry['width_only'] = x, f, geo[:, 6]
        geometry['printed'] = geo[:, :3], geo[:, 5], geo[:, 6]
        for label, args in geometry.items():
            fields = [data[f'vq_{m}_{i}']/1.e9 for m in wet.MODELS]
            v, q = np.stack(fields, axis=-1).transpose(1, 0, 2)
            energy = np.array([data[f'row_{m}_{i}'][-1] for m in wet.MODELS])
            charge, e = electrostatics(*args, v)
            deviations.setdefault(label, []).append([abs(charge-q).max(), abs(e-energy).max()])
    return {k: np.max(v, axis=0).tolist() for k, v in deviations.items()}


def crossed(method, level):
    """Change only the width table and final switch screen on CH2."""
    from benchmarks import utd_cpcm_orca as radical
    tag = {'uhf': 'uhf-rpa', 'pbe0': 'pbe0-tda'}[method]
    for n in (110, 302, 590):
        suffix = '' if n == 110 else f'-leb-{n}'
        source = radical.ARCHIVE if n == 110 else radical.PROBE_ARCHIVE
        name = f'ch2-{tag}-opt{suffix}'
        with np.load(source, allow_pickle=False) as data:
            for table in ('jcp2005', 'jpcb2005'):
                for cutoff in (None, 1.e-7):
                    row = radical.compare(data, name, point=True, level=level,
                                          width_table=table, switch_cutoff=cutoff)
                    yield dict(width_table=table, switch_cutoff=cutoff, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--iron', action='store_true')
    parser.add_argument('--td', choices=('water', 'radicals', 'probes'))
    parser.add_argument('--cross', choices=('uhf', 'pbe0'))
    parser.add_argument('--level', type=int, choices=range(10), default=5)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.orca, args.archive)
        return
    if args.orca:
        parser.error('--orca requires a fresh --collect directory')
    print('widths', json.dumps(scales(args.archive)), flush=True)
    print('relative Born residual', json.dumps(unit_sphere()), flush=True)
    with np.load(wet.ARCHIVE, allow_pickle=False) as data:
        print('max unscaled charge and energy errors', json.dumps(fixed_fields(data)), flush=True)
        if args.iron:
            for name in wet.MODELS:
                print(name, json.dumps(wet.compare(data, name, True, **MATCH)), flush=True)
    if args.cross:
        for row in crossed(args.cross, args.level):
            print('cross', json.dumps(row, allow_nan=False), flush=True)
    if args.td:
        from benchmarks import td_cpcm_orca as water, utd_cpcm_orca as radical
        if args.td == 'water':
            for name, reference in json.loads(water.ARCHIVE.read_text())['cases'].items():
                for options in ({}, MATCH):
                    row = water.compare(name, reference, point=True, **options)
                    print(name, options, json.dumps(row), flush=True)
        else:
            source = radical.ARCHIVE if args.td == 'radicals' else radical.PROBE_ARCHIVE
            with np.load(source, allow_pickle=False) as data:
                for name in json.loads(str(data['cases'])):
                    for options in ({}, MATCH):
                        row = radical.compare(data, name, point=True, **options)
                        print(name, options, json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
