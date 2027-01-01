"""Audit MOIST radii, individual overrides, molecular gradients and NumFreq.

Run --folder DIR --orca /path/to/orca to create a fresh reference tree.
Omit --orca to reread those files. --save writes the numerical archive.
The isolated-element probes only check parameter selection. Electronic
observables come from separate converged HF/def2-SVP calculations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto, scf
from pyscf.data.elements import ELEMENTS

from benchmarks import isodensity_orca as iso
from benchmarks import moist_hessian_orca as native
from benchmarks import _moist_surface as surface
from benchmarks.draco_orca import run
from electrolites import moist, pressure
from electrolites.moist_radii import RadiiSet

DATA = Path(__file__).with_name('data')/'moist_radii_orca7.json'
UNITS = dict(energy='Eh', gradient='Eh/bohr', hessian='Eh/bohr^2', geometry='bohr',
             radii='bohr', area='bohr^2', frequency='cm^-1', mass='u', step='bohr',
             dipole='e', ir='km/mol')
SETS = ('gauss', 'orca_radii', 'cpcm_radii', 'cosmo_radii', 'smd', 'bondi', 'd3')
STEPS = dict(quarter=surface.STEP/4., half=surface.STEP/2.,
             fine=surface.STEP, coarse=surface.STEP*2.)
OTHER = {'nacl': 'Na 0 0 0\nCl .2 -.1 4.44', 'zn': 'Zn 0 0 0'}


@dataclass(frozen=True)
class Case:
    directives: str
    molecule: str = 'water'
    cavity: str = 'DROP'
    key: str = 'cpcm'
    freq: bool = False
    point: bool = True

    def mol(self):
        if self.molecule in OTHER:
            return gto.M(atom=OTHER[self.molecule], unit='Bohr', basis='def2-svp', verbose=0)
        return iso._geometry(self.key)

    def deck(self, step=None):
        cavity = 'SVDW-DROP' if self.cavity == 'DROP' else self.cavity
        text = iso.deck(self.key, job='NumFreq' if step else 'EnGrad', full=True,
                        increment=step, cavity=cavity, points=110, point=self.point)
        if self.molecule in OTHER:
            text = text.split('* xyz')[0]+'* xyz 0 1\n'+OTHER[self.molecule]+'\n*\n'
        return text.replace('%moist\n', f'%moist\n {self.directives}\n')

    def radii(self):
        options = {}
        name = re.search(r'RadiiSet (\w+)', self.directives)
        scale = re.search(r'Scale_Gauss ([-\d.]+)', self.directives)
        if name:
            options['name'] = name[1]
        if scale:
            options['scale_gauss'] = float(scale[1])
        for key, pattern in [('elements', r'Radius\[(\d+)\] ([-\d.]+)'),
                             ('atoms', r'AtomRadii\((\d+),([-\d.]+)\)')]:
            options[key] = {int(i): float(x) for i, x in re.findall(pattern, self.directives)}
        return RadiiSet(**options)

    def scf(self, gpu):
        mol = self.mol()
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        if gpu:
            mf = mf.to_gpu()
            mf.direct_scf = False
        opts = {} if self.cavity == 'ISWIG' else dict(
            scheme='ORCA7', wleb_prune=0, drop_tolerance=1.e-13)
        mf = moist.attach(mf, 'IEF-PCM' if self.key == 'iefpcm' else 'C-PCM', 78.355,
                          cavity=self.cavity, point_potential=self.point,
                          radii_table=self.radii(), lebedev_order=17, **opts)
        if self.key == 'mix':
            mf = pressure.attach(mf, gostshyp=10., pv=2.)
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=250)
        if not mf.converged:
            raise RuntimeError('SCF did not converge')
        return mf


CASES = {f'{molecule}-{name}': Case('RadiiSet '+name, molecule)
         for molecule in ('water', 'nacl') for name in SETS}
CASES.update({
    'scale': Case('RadiiSet orca_radii\n Scale_Gauss 1.1'),
    'scale-overrides': Case('RadiiSet orca_radii\n Scale_Gauss 1.1\n Radius[1] 1.45\n AtomRadii(1,1.515)'),
    'zero-based': Case('AtomRadii(0,2.1)'),
    'element': Case('Radius[8] 1.9'),
    'both': Case('RadiiSet gauss\n Radius[1] 1.4\n AtomRadii(1,1.5)', freq=True),
    'reverse': Case('RadiiSet gauss\n AtomRadii(1,1.5)\n Radius[1] 1.4'),
    'duplicate': Case('AtomRadii(1,1.5)\n AtomRadii(1,1.8)'),
    'zn-element': Case('RadiiSet bondi\n Radius[30] 1.81', 'zn'),
    'zn-atom': Case('RadiiSet bondi\n AtomRadii(0,1.81)', 'zn'),
    'cfc': Case('RadiiSet smd\n AtomRadii(2,1.35)', cavity='CFC-DROP', key='iefpcm', freq=True),
    'radical': Case('RadiiSet cpcm_radii\n AtomRadii(1,1.48)', 'nh2', 'ISWIG', key='nh2'),
    'mixed': Case('RadiiSet bondi\n Radius[8] 1.91\n AtomRadii(1,1.45)',
                  cavity='ISWIG', key='mix', freq=True),
    'contour': Case('RadiiSet gauss\n AtomRadii(2,1.35)', cavity='ISODENSITY'),
})
REJECTED = {
    'scale': (Case('RadiiSet gauss\n Scale_Gauss 1.2'), 'SCALE_GAUSS in %moist only applies to'),
    'zero-scale': (Case('RadiiSet orca_radii\n Scale_Gauss 0'), 'SCALE_GAUSS in %moist must be positive'),
    'zero-radius': (Case('Radius[8] 0'), 'RADIUS[8] in %moist must be a positive radius'),
    'negative': (Case('AtomRadii(0,-1)'), 'AtomRadii(0, ...) in %moist must be a positive radius'),
    'index': (Case('AtomRadii(3,1.55)'), 'Atom for user-defined radius does not exist'),
    'rahm': (Case('RadiiSet rahm'), 'Invalid assignment in MOIST block'),
    'missing': (Case('RadiiSet bondi', 'zn'), 'No valid radius for atomic number 30'),
}


def _table_inputs():
    """Nonphysical two-electron probes for parameter selection, never energies."""
    for name in SETS:
        if name == 'bondi':
            zs = [*range(1, 21), *range(31, 39), *range(49, 57), *range(81, 89)]
        else:
            zs = list(range(1, 95 if name in ('d3', 'cosmo_radii') else 119))
        for start in range(0, len(zs), 12):
            group = zs[start:start+12]
            xyz = '\n'.join(f'{ELEMENTS[z]} {i*18} 0 0 NewGTO S 1 1 1.0 1.0 end'
                            for i, z in enumerate(group))
            remove = ''.join(f'DelECP {ELEMENTS[z]}\n' for z in group if 37 <= z <= 86)
            ecp = '%basis\n'+remove+'end\n' if remove else ''
            inp = (f'! HF Bohrs HCore NoAutoStart CPCM(water) ISWIG\n%maxcore 1300\n'
                   f'%moist Num_Leb 50 RadiiSet {name} end\n{ecp}* xyz {sum(group)-2} 1\n{xyz}\n*\n')
            yield f'{name}-{group[0]}', name, group, inp


def _echo(path, inp, out):
    echo = re.findall(r'^\| *\d+> (.*)$', out, re.M)
    if ((path/'case.inp').read_text() != inp or 'Program Version 7.0.0' not in out
            or 'moist version: 1.2.1-alpha' not in out or 'v1.2.1-alpha (ba52c8c)' not in out
            or echo[:-1] != inp.splitlines()):
        raise ValueError(f'unexpected ORCA reference or changed input at {path}')


def _atom_block(path, suffix, name, n):
    lines = (path/('case.'+suffix)).read_text().splitlines()
    if int(lines[0].split()[0]) != n or f'MOIST radii ({name.upper()})' not in lines[3]:
        raise ValueError(f'unexpected native radii at {path}')
    marker, = [i for i, line in enumerate(lines) if 'CARTESIAN COORDINATES (A.U.) + RADII' in line]
    atoms = [line.split() for line in lines[marker+2:marker+2+n]]
    return int(lines[1].split()[0]), atoms


def _table(folder, exe, item):
    key, name, group, inp = item
    path = folder/'tables'/key
    out = iso._prepare(path, inp, exe)
    _echo(path, inp, out)
    block = out.split('Radii:\n')[-1].split('Cavity results:')[0]
    if ('Components used: ISWIG CAVITY, CPCM' not in out
            or not re.search(r'Type\s+\.\.\.\s+'+name.upper()+r'\b', block)):
        raise ValueError(f'wrong radii table at {path}')
    rows = re.findall(r'^\s+(\d+) +(\w+) +([\d.]+) +([\d.]+)\s*$', block, re.M)
    if [(int(z), a) for z, a, _, _ in rows] != [(z, ELEMENTS[z]) for z in group]:
        raise ValueError(f'incomplete atom set at {path}')
    _, atoms = _atom_block(path, 'cpcm', name, len(group))
    if ([int(row[4]) for row in atoms] != group
            or any(list(map(float, row[:3])) != [18*i, 0., 0.] for i, row in enumerate(atoms))):
        raise ValueError(f'inconsistent atomic labels or positions at {path}')
    return key, dict(input=inp, rows=[[int(z), float(a), float(b), float(atom[3])]
                                     for (z, _, a, b), atom in zip(rows, atoms)])


def _reject(folder, exe, name):
    path = folder/'rejected'/name
    case, message = REJECTED[name]
    if exe:
        try:
            run(exe, path, case.deck())
        except subprocess.CalledProcessError:
            pass
        else:
            raise ValueError(f'ORCA accepted invalid radii at {path}')
    out = (path/'case.out').read_text()
    if ((path/'case.inp').read_text() != case.deck() or 'Program Version 7.0.0' not in out
            or message not in out or 'ORCA TERMINATED NORMALLY' in out):
        raise ValueError(f'unexpected rejection at {path}')
    return name, dict(input=case.deck(), message=message)


def _files(case):
    if case.key == 'mix':
        return ('cpcm', 'pv', 'gostshyp')
    return ('iefpcm' if case.key == 'iefpcm' else 'cpcm',)


def _molecular(folder, exe, name):
    path = folder/'cases'/name
    case = CASES[name]
    mol = case.mol()
    inp = case.deck()
    out = iso._prepare(path, inp, exe)
    _echo(path, inp, out)
    user = path/'case.userradii'
    sequence = re.findall(r'AtomRadii\((\d+),([-\d.]+)\)', case.directives)
    observed = [line.split() for line in user.read_text().splitlines()] if user.exists() else []
    if [(int(i), float(r)) for i, r in observed] != [(int(i), float(r)) for i, r in sequence]:
        raise ValueError(f'changed order or value of fixed atom overrides at {path}')
    suffixes = _files(case)
    n, atoms = _atom_block(path, suffixes[0], case.radii().name, mol.natm)
    esp = 'point' if case.point else 'Gaussian'
    cavity = {'DROP': 'SVDW-DROP', 'ISODENSITY': 'ISODENSITY-DROP'}.get(case.cavity, case.cavity)
    label = {'iefpcm': 'IEF-PCM', 'mix': 'CPCM + PV + GOSTSHYP'}.get(case.key, 'CPCM')
    if (f'Components used: {cavity} CAVITY, {label}' not in out
            or not re.search(r'ESP integrals +\.\.\. +'+esp+r'\s*$', out, re.M)
            or not re.search(r'Epsilon +\.\.\. +78\.355000', out)
            or not re.search(r'(?:Number of Leb\. points|num_leb) +\.\.\. +110\b', out)
            or (cavity != 'ISWIG' and not re.search(r'Main tolerance +\.\.\. +1.00E-13', out))):
        raise ValueError(f'unexpected ORCA model at {path}')
    raw = [x for x in (path/'case.engrad').read_text().splitlines()
           if x.strip() and not x.startswith('#')]
    energy = float(re.findall(r'FINAL SINGLE POINT ENERGY +([-.0-9]+)', out)[-1])
    if (len(raw) != 2+4*mol.natm or int(raw[0]) != mol.natm or abs(energy-float(raw[1])) > 1.e-9
            or not np.allclose(np.array([x.split() for x in raw[2+3*mol.natm:]], float),
                               np.column_stack((mol.atom_charges(), mol.atom_coords())),
                               atol=5.01e-8, rtol=0.)):
        raise ValueError(f'inconsistent EnGrad at {path}')
    result = dict(input=inp, energy=energy, gradient=list(map(float, raw[2:2+3*mol.natm])),
                  charges=[int(x[4]) for x in atoms], bohr=[list(map(float, x[:3])) for x in atoms],
                  radii=[float(x[3]) for x in atoms], points=n,
                  surface={suffix: surface._surface(path, suffix, n) for suffix in suffixes})
    if case.freq:
        for key, step in STEPS.items():
            result[key] = native._measurement(case, path/key, case.deck(step), exe,
                                              step=step, lebedev_points=110)
            _echo(path/key, case.deck(step), (path/key/'case.out').read_text())
    return name, result


def generate(folder, exe=None, workers=1):
    with ThreadPoolExecutor(workers) as pool:
        tables = dict(pool.map(lambda args: _table(folder, exe, args), _table_inputs()))
        rejected = dict(pool.map(lambda key: _reject(folder, exe, key), REJECTED))
        cases = dict(pool.map(lambda key: _molecular(folder, exe, key), CASES))
    return _validate(dict(program='ORCA 7.0.0', moist='1.2.1-alpha (ba52c8c)', units=UNITS,
                          table_columns=['Z', 'angstrom', 'bohr', 'cpcm_bohr'], tables=tables,
                          rejected=rejected, cases=cases))


def _validate(data):
    tables = data['tables']
    if (data['program'] != 'ORCA 7.0.0' or data['moist'] != '1.2.1-alpha (ba52c8c)'
            or data['units'] != UNITS or data['table_columns'] != ['Z', 'angstrom', 'bohr', 'cpcm_bohr']
            or set(tables) != {entry[0] for entry in _table_inputs()}
            or set(data['cases']) != set(CASES)
            or data['rejected'] != {k: dict(input=c.deck(), message=m)
                                    for k, (c, m) in REJECTED.items()}):
        raise ValueError('inconsistent ORCA archive')
    for key, _, zs, inp in _table_inputs():
        item = tables[key]
        rows = np.asarray(item['rows'])
        if (item['input'] != inp or rows.shape != (len(zs), 4)
                or not np.array_equal(rows[:, 0], zs) or not np.isfinite(rows).all()
                or np.any(rows <= 0.) or abs(rows[:, 1]-.52917721*rows[:, 3]).max() > 5.01e-5
                or abs(rows[:, 2]-rows[:, 3]).max() > 5.01e-5):
            raise ValueError(f'inconsistent table for {key}')
    for name, case in CASES.items():
        row = data['cases'][name]
        mol = case.mol()
        if (row['input'] != case.deck() or row['charges'] != mol.atom_charges().tolist()
                or not np.allclose(row['bohr'], mol.atom_coords(), rtol=0., atol=1.e-9)
                or len(row['radii']) != mol.natm or min(row['radii']) <= 0.
                or len(row['gradient']) != 3*mol.natm
                or not np.isfinite([row['energy'], *row['gradient'], *row['radii']]).all()
                or row['points'] <= 0 or set(row['surface']) != set(_files(case))):
            raise ValueError(f'inconsistent molecular control for {name}')
        for suffix, points in row['surface'].items():
            columns = surface.columns(suffix)
            points = np.asarray(points)
            if (points.shape != (row['points'], len(columns)) or not np.isfinite(points).all()
                    or (points[:, 3] < 0.).any()
                    or not np.isin(points[:, columns.index('atom')], np.arange(mol.natm)).all()):
                raise ValueError(f'inconsistent {suffix} surface for {name}')
        if set(row).intersection(STEPS) != (set(STEPS) if case.freq else set()):
            raise ValueError(f'incomplete step sequence for {name}')
        if case.freq:
            for key, step in STEPS.items():
                sample = row[key]
                if (sample['step'] != step or len(sample['mass']) != 3 or min(sample['mass']) <= 0.
                        or list(map(len, sample['hessian'])) != list(range(9, 0, -1))
                        or np.shape(sample['dipole']) != (9, 3) or len(sample['frequency']) != 3
                        or len(sample['ir']) != 3 or sample['mass'] != row['fine']['mass']
                        or not np.isfinite(np.concatenate([*sample['hessian'], *sample['dipole'],
                                                            sample['frequency'], sample['mass'],
                                                            sample['ir']])).all()):
                    raise ValueError(f'inconsistent numerical Hessian for {name}')
    return data


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def compare_tables(data):
    """Setup table at four decimals and the .cpcm atom block at nine decimals."""
    errors = {}
    for key, name, zs, _ in _table_inputs():
        item = errors.setdefault(name, dict(count=0, angstrom=0., bohr=0., cpcm_bohr=0.))
        item['count'] += len(zs)
        spec = RadiiSet(name)
        for i, column in enumerate(data['table_columns'][1:], 1):
            native_values = np.asarray(data['tables'][key]['rows'])[:, i]
            unit = 'angstrom' if column == 'angstrom' else 'bohr'
            values = [spec.element(z, unit=unit) for z in zs]
            item[column] = max(item[column], float(abs(native_values-values).max()))
    return errors


def compare(name, row, gpu=False):
    from electrolites._population import host
    case = CASES[name]
    mf = case.scf(gpu)
    grad = host(mf.nuc_grad_method().kernel()).ravel()
    radii = np.asarray(mf.with_solvent._host['R_J'])
    out = dict(name=name, gpu=gpu, energy=float(mf.e_tot)-row['energy'],
               gradient=float(abs(grad-row['gradient']).max()),
               radii=float(abs(radii-row['radii']).max()), **surface.point_errors(mf, row))
    if case.freq:
        _, errors = surface.frequency_errors(mf, row['fine'], row['coarse'],
                                             [row[k] for k in STEPS])
        out.update(errors)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--case', nargs='+', choices=CASES)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if (args.orca or args.save) and not args.folder:
        parser.error('--orca and --save require --folder')
    if args.orca and args.folder.exists() and any(args.folder.iterdir()):
        parser.error('use a fresh ORCA reference directory')
    if args.folder:
        data = generate(args.folder, args.orca.resolve() if args.orca else None, args.workers)
        if args.save:
            text = json.dumps(data, allow_nan=False, separators=(',', ':'))
            args.data.write_text(text.replace('],[', '],\n[')+'\n')
    else:
        data = read(args.data)
    print(json.dumps(compare_tables(data), allow_nan=False), flush=True)
    for name in args.case or CASES:
        print(json.dumps(compare(name, data['cases'][name], args.gpu), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
