"""GFN0-xTB gas-phase energy, gradient, term and orbital controls.

Record a fresh experiment with --run /path/to/otool_xtb --work FRESH
or read existing results with --extract --work DIRECTORY. With neither
option, compare the native implementation to the reference archive.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto
from pyscf.data.elements import ELEMENTS, charge

from benchmarks.gfn_parameters import MOLECULES
from benchmarks.xtb_orca import MOLECULES as ORCA

ARCHIVE = Path(__file__).with_name('data')/'gfn0.json'
BOHR = .529177210904492434
VERSION = '6.8.0 (4b8c987066c7e9bd0c2b727ce026fb9a581c273a)'


def cases():
    base = dict(MOLECULES)
    for k, (q, s, rows) in ORCA.items():
        base[k] = (q, s+1, ';'.join(' '.join(map(str, row)) for row in rows))
    base.update({
        'h2': (0, 1, 'H 0 0 0;H .03 0 .71'),
        'h2p': (1, 2, 'H 0 0 0;H 0 .04 1.03'),
        'co2': (0, 1, 'C 0 0 0;O .04 .01 1.16;O -.01 .02 -1.15'),
        'h2s': (0, 1, 'S 0 0 0;H 1.34 0 .01;H -.1 1.34 .03'),
        'cuf': (0, 1, 'Cu 0 0 0;F .07 .04 1.82'),
        'cu2': (0, 1, 'Cu .01 .03 .04;Cu 0 0 2.26'),
        'hcl': (0, 1, 'H 0 0 0;Cl .05 .02 1.27'),
        'xe': (0, 1, 'Xe 0 0 0'),
        'hf': (0, 1, 'H 0 0 0;F 0 .01 .919'),
        'bf': (0, 1, 'B 0 0 0;F .001 0 1.26'),
        'o2': (0, 3, 'O 0 0 0;O .03 .02 1.204'),
        'h': (0, 2, 'H .07 0 .1'),
        'si4': (0, 1, 'Si 0 0 0;H .84 .84 .84;H -.84 -.84 .84;H -.84 .84 -.84;H .84 -.84 -.84'),
        'mol': (0, 1, 'N .3 0 .01;C -.81 .17 .90;O -1.91 .11 .36;H .43 .8 -.58;H 1.18 -.23 .45;H -.72 .27 2.00'),
        'clm': (-1, 1, 'Cl .03 .02 .01'),
        'mg': (2, 1, 'Mg .01 .02 .03'),
        'he': (0, 1, 'He 0 0 0'),
        'li2': (0, 1, 'Li .13 .09 .01;Li .05 .04 2.67'),
        'i2': (0, 1, 'I .01 0 0;I .03 .04 2.66'),
        'lih': (0, 1, 'Li .11 0 0;H .01 .02 1.65'),
        'nh3': (0, 1, 'N 0 0 .2;H .950 0 -.13;H -.475 .825 -.127;H -.475 -.825 -.127'),
    })
    return base


def probes():
    cases = {}
    for z, symbol in enumerate(ELEMENTS[1:87], 1):
        r = 1.12 if z <= 10 else (1.65 if z <= 18 else 2.01)
        atoms = f'{symbol} .01 .02 .03;H .13 -.03 {r}'
        mult = 1 + (z+1) % 2
        if 57 <= z <= 71 and z % 2 == 0:
            # The trivalent 4f core convention reverses parity for one
            # such atom. Two permit a consistent all-electron input spin.
            atoms += f';{symbol} .32 .15 {2*r}'
            mult = 2
        cases['probe_'+symbol] = (0, mult, atoms)
    return cases


def geom(case, move=0.):
    q, mult, text = case
    items = [row.split() for row in text.split(';')]
    xyz = np.array([x[1:] for x in items], float)/BOHR
    if move:
        xyz[1, 0] += move
    return [a[0] for a in items], xyz, q, mult-1


def molecule(case, delta=None):
    symbols, xyz, q, spin = geom(case)
    if delta is not None:
        xyz += delta
    return gto.M(atom=list(zip(symbols, xyz)), charge=q, spin=spin, unit='Bohr',
                 basis=[[0, [1., 1.]]], verbose=0)


def deck(case, solvent='gas', move=0., model='alpb'):
    symbols, xyz, q, spin = geom(case, move)
    text = ''.join(' '.join(f'{v:.16g}' for v in row)+' '+a.lower()+'\n'
                   for a, row in zip(symbols, xyz))
    options = ['coord', '--gfn', '0', '--grad', '--json', '--chrg', str(q), '--uhf',
               str(spin), '--parallel', '1', '--norestart', '--acc', '0.01']
    if solvent != 'gas':
        if model not in ('alpb', 'cosmo'):
            raise ValueError('expected alpb or cosmo')
        options += ['--'+model, solvent]
    return '$coord\n'+text+'$end\n', options


def digest(case, *options):
    text, args = deck(case, *options)
    return sha256((text+' '.join(args)).encode()).hexdigest()


def execute(exe, folder, case, *options):
    text, args = deck(case, *options)
    folder.mkdir()
    (folder/'coord').write_text(text)
    with (folder/'run.out').open('w') as f:
        subprocess.run([exe, *args], cwd=folder, stdout=f, stderr=subprocess.STDOUT,
                       check=True, timeout=120,
                       env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                OPENBLAS_NUM_THREADS='1'))


def extract(folder, case, *options):
    coord, args = deck(case, *options)
    names, xyz, q, spin = geom(case, *options[1:2])
    out = (folder/'run.out').read_text()
    info = json.loads((folder/'xtbout.json').read_text())
    if ((folder/'coord').read_text() != coord or 'normal termination of xtb' not in out
            or not info['program call'].endswith(' '+' '.join(args))
            or info['xtb version'] != VERSION or info['method'] != 'GFN0-xTB'
            or info['number of unpaired electrons'] != spin):
        raise ValueError(f'wrong input, method, version, spin or termination in {folder}')
    terms = {k: float(v) for k, v in re.findall(r':: +(.+?)\s+([-0-9.]+) Eh +::', out)}
    fields = (folder/'coord.engrad').read_text().split('#')
    grad = np.fromstring(fields[9], sep=' ').reshape(-1, 3)
    positions = np.fromstring(fields[12], sep=' ').reshape(-1, 4)
    energy = float(fields[6])
    n = len(names)
    if (int(fields[3]) != n or grad.shape != xyz.shape
            or not np.array_equal(positions[:, 0], [charge(a) for a in names])
            or not np.allclose(positions[:, 1:], xyz, rtol=0, atol=5.1e-8)
            or abs(energy-terms['total energy']) > 1.e-11
            or abs(energy-info['total energy']) > 5.1e-9
            or abs(sum(info['partial charges'])-q) > n*5.1e-9):
        raise ValueError(f'stale engrad or inconsistent energy or charge in {folder}')
    data = {name: terms[label] for name, label in (
        ('band', 'H0 energy'), ('repulsion', 'repulsion energy'),
        ('electrostatic', 'electrostat energy'), ('dispersion', 'dispersion energy'),
        ('short_range', 'short-range corr.'))}
    if abs(sum(data.values())-energy) > 4.e-12:
        raise ValueError(f'energy sum inconsistent in {folder}')
    if '--alpb' in args or '--cosmo' in args:
        data.update(cavity=terms['-> Gsasa'], shift=terms['-> Gshift'])
    return dict(sha256=digest(case, *options), energy=energy, gradient=grad.tolist(), terms=data,
                charges=info['partial charges'], dipole=info['dipole / a.u.'],
                levels_ev=info['orbital energies / eV'], occupations=info['fractional occupation'])


def errors(mf, gradient, record):
    def diff(a, b):
        return float(np.abs(np.asarray(a)-b).max())

    c = mf.components
    err = dict(energy=abs(mf.e_tot-record['energy']), gradient=diff(gradient, record['gradient']),
               charges=diff(mf.charges, record['charges']), dipole=diff(mf.dipole(), record['dipole']),
               levels_ev=diff(mf.mo_energy*27.21138505, record['levels_ev']),
               occupations=diff(mf.mo_occ, record['occupations']))
    for name, ref in record['terms'].items():
        value = c['hamiltonian']+c['entropy'] if name == 'band' else c[name]
        if name == 'electrostatic':
            value += sum(c.get(k, 0.) for k in ('electrostatic_solvation', 'hydrogen_bond',
                                                 'shift', 'cavity'))
        err[name] = abs(value-ref)
    return err


def displacement(shape):
    dr = np.random.default_rng(421).normal(size=shape)
    return dr/np.linalg.norm(dr)


def direction(case, driver, gradient, h=.001):
    """Five-point free-energy difference along an independent displacement."""
    dr = displacement(gradient.shape)
    e = [driver(molecule(case, k*h*dr)).kernel() for k in (-2, -1, 1, 2)]
    return abs((e[0]-8*e[1]+8*e[2]-e[3])/(12*h)-np.sum(gradient*dr))


def summarize(err):
    for metric in next(iter(err.values())):
        key = max(err, key=lambda k: err[k][metric])
        print(f'{metric:22s} {err[key][metric]:.6g}  {key}')


def replay(path, device, fd):
    from electrolites.gfn0 import GFN0

    def driver(mol):
        return GFN0(mol, device=device)

    archive = json.loads(path.read_text())
    records = archive['cases']
    systems = {**cases(), **probes()}
    if archive['version'] != VERSION or records.keys() != systems.keys():
        raise ValueError('incomplete archive or wrong version')
    results = {}
    for key, case in systems.items():
        ref = records[key]
        if ref['sha256'] != digest(case):
            raise ValueError(f'stale reference for {key}')
        mf = driver(molecule(case)).run()
        g = mf.gradient()
        results[key] = errors(mf, g, ref)
        if fd:
            results[key]['fd'] = direction(case, driver, g)
    print(f'{device} {len(systems)} structures')
    summarize(results)
    return results


def parser(doc, archive, *, orca_archive=None):
    ap = argparse.ArgumentParser(description=doc)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path, metavar='EXECUTABLE')
    mode.add_argument('--extract', action='store_true')
    if orca_archive is not None:
        mode.add_argument('--orca', type=Path)
    ap.add_argument('--work', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--fd', action='store_true')
    args = ap.parse_args()
    orca = getattr(args, 'orca', None)
    if args.out is None:
        args.out = orca_archive if orca else archive
    if args.run or args.extract or orca:
        if not args.work:
            ap.error('--work required')
        if args.run or orca:
            args.work.mkdir(parents=True, exist_ok=True)
            if any(args.work.iterdir()):
                ap.error('work directory must be empty')
    return args


def write(path, data):
    rows = [f'    {json.dumps(key)}: {json.dumps(val, allow_nan=False)}' for key, val in data.items()]
    header = '{\n  "version": '+json.dumps(VERSION)+',\n  "cases": {\n'
    path.write_text(header+',\n'.join(rows)+'\n  }\n}\n')


def main():
    args = parser(__doc__, ARCHIVE)
    if not (args.run or args.extract):
        replay(args.out, args.device, args.fd)
        return
    systems = {**cases(), **probes()}

    def record(key):
        folder = args.work/(key+'_gas')
        if args.run:
            execute(args.run.resolve(), folder, systems[key])
        return key, extract(folder, systems[key])

    with ThreadPoolExecutor(args.jobs) as pool:
        write(args.out, dict(pool.map(record, systems)))


if __name__ == '__main__':
    main()
