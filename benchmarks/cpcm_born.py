"""Check two C-PCM width tables against Born theory and one-center ORCA energies."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto, scf
from pyscf.dft.gen_grid import LEBEDEV_ORDER

from benchmarks import cpcm_widths as check
from electrolites import td_point_potential as point

ARCHIVE = Path(__file__).parent/'data/cpcm_born_orca7.json'


def deck(n):
    solvent = ' CPCM(Water)' if n else ''
    surface = f'%cpcm\n num_leb {n}\nend\n' if n else ''
    return f"""! RHF{solvent} VeryTightSCF NoRI NoCOSX Bohrs NoAutoStart NoSym
{surface}%basis
 NewGTO Li
  S 1
   1 4.0 1.0
  S 1
   1 1.0 1.0
 end
end
* xyz 1 1
 Li 0 0 0
*
"""


def _digest():
    return hashlib.sha256(''.join(deck(n) for n in (0, *check.SIZES)).encode()).hexdigest()


def parse(folder, n):
    path = folder/str(n)/'calc.inp'
    text = path.with_suffix('.out').read_text()
    if (deck(n) != path.read_text() or not re.search(r'Program Version 7\.0\.0\b', text)
            or text.count('ORCA TERMINATED NORMALLY') != 1 or 'SCF CONVERGED AFTER' not in text):
        raise ValueError(f'check input and SCF convergence at {path}')
    energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+([-.0-9]+)', text)
    row = dict(energy=float(energy))
    if not n:
        return row
    eps, = re.findall(r'^\s*Epsilon\s+\.\.\.\s+([0-9.]+)', text, re.M)
    diel, = re.findall(r'CPCM Dielectric\s+:\s+([-.0-9]+) Eh', text)
    lines = path.with_suffix('.cpcm').read_text().splitlines()

    def parameter(label):
        value, = [line.split()[0] for line in lines if '# '+label in line]
        return float(value)

    coord, = [i for i, s in enumerate(lines) if 'CARTESIAN COORDINATES' in s]
    x, y, z, radius, charge = map(float, lines[coord+2].split())
    start, = [i+1 for i, s in enumerate(lines) if 'Switch_F' in s]
    points = np.loadtxt(lines[start:])
    if (parameter('Number of atoms') != 1 or (x, y, z, charge) != (0., 0., 0., 3.)
            or parameter('Number of Leb.') != n or parameter('Number of surface points') != n
            or parameter('cutoff switching') != 1.e-7 or float(eps) != check.wet.EPS
            or abs(parameter('CPCM dielectric energy')-float(diel)) > 5.1e-10
            or points.shape != (n, 10) or not np.isfinite(points).all()
            or not np.all(points[:, 7] == 1.) or not np.all(points[:, 9] == 0.)):
        raise ValueError(f'unexpected cavity at {path}')
    np.testing.assert_allclose(np.linalg.norm(points[:, :3], axis=1), radius, atol=1.5e-9, rtol=0)
    v, q = points[:, 4:6].T
    if max(abs(v-1./radius)) > 1.e-9 or abs(.5*check.wet.FACTOR*v@q-float(diel)) > n*1.e-10:
        raise ValueError(f'check printed potential and charge at {path}')
    row.update(radius=radius, dielectric=float(diel), potential_range=[v.min(), v.max()],
               unscaled_charge=q.sum())
    return row


def collect(folder, orca, archive):
    rows = {}
    for n in (0, *check.SIZES):
        if orca:
            path = folder/str(n)/'calc.inp'
            path.parent.mkdir(parents=True)
            path.write_text(deck(n))
            with path.with_suffix('.out').open('w') as out:
                subprocess.run([str(orca.resolve()), path.name], cwd=path.parent, stdout=out,
                               stderr=subprocess.STDOUT, check=True)
        rows[n] = parse(folder, n)
    archive.write_text(json.dumps(dict(version='ORCA 7.0.0', inputs=_digest(), rows=rows),
                                  indent=2, allow_nan=False)+'\n')


def compare(archive=ARCHIVE):
    data = json.loads(archive.read_text())
    rows = data['rows']
    if (data['inputs'] != _digest() or data['version'] != 'ORCA 7.0.0'
            or set(map(int, rows)) != {0, *check.SIZES}):
        raise ValueError('mismatched Born archive')
    result = {}
    for n, sphere in check.unit_sphere().items():
        row = rows[str(n)]
        rad, diel = row['radius'], row['dielectric']
        born = -.5*check.wet.FACTOR/rad
        error = diel/born-1.
        fields = np.array(row['potential_range'])
        vacuum = row['energy']-diel-rows['0']['energy']
        if (rad != rows['14']['radius'] or not 4. < rad < 4.2
                or not abs(vacuum) < 2.e-12 or not max(abs(fields-1./rad)) < 1.e-9
                or not abs(row['unscaled_charge']+1.+error) < n*5.1e-10):
            raise ValueError('solution or polarization field changed')
        result[n] = dict(**sphere, orca=error, delta_e=diel-born,
                         residual=error-sphere['jpcb2005'])
    return result


def solve(n, table, archive=ARCHIVE, gpu=False):
    """Attach the production point-potential surface and reconverge the RHF solute."""
    row = json.loads(archive.read_text())['rows'][str(n)]
    mol = gto.M(atom='Li 0 0 0', charge=1, unit='Bohr', verbose=0,
                basis={'Li': [[0, [4., 1.]], [0, [1., 1.]]]})
    mf = scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    order, = [key for key, value in LEBEDEV_ORDER.items() if value == n]
    mf = point.attach(mf, width_table=table, lebedev_order=order, switch_cutoff=1.e-7)
    mf.with_solvent.radii_table = np.array([0., 0., 0., row['radius']])
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('Li+ SCF not converged')
    diel = float(mf.with_solvent.e)
    return dict(relative=diel/(-.5*check.wet.FACTOR/row['radius'])-1.,
                delta_e=float(mf.e_tot)-row['energy'], delta_diel=diel-row['dielectric'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--scf', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.orca, args.archive)
        return
    if args.orca:
        parser.error('--orca requires a fresh --collect directory')
    for n, row in compare(args.archive).items():
        if args.scf or args.gpu:
            for table in ('jcp2005', 'jpcb2005'):
                row[table+'_scf'] = solve(n, table, args.archive, args.gpu)
        print(n, json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
