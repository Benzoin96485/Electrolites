"""Independent heavy-atom and zero-virtual-space gCP controls.

    python -m benchmarks.composite_3c_pairs
    python -m benchmarks.composite_3c_pairs --run DIR --orca-dir DIR_ORCA --data new.json

The 8 HF-3c dimers use 9 ORCA EnGrad calculations each. The isolated
gCP controls use the otool_gcp executable from the same installation.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto
from pyscf.data.elements import ELEMENTS
from pyscf.lib import param

from benchmarks.composite_3c import deck
from benchmarks.composite_3c_gradient import read
from electrolites import _gcp_overlap as sto
from electrolites.composite_3c import _gcp, _spec, corrections

DATA = Path(__file__).with_name('data')/'composite_3c_pairs_orca7.json'
PAIRS = ('Be-He', 'Be-Ne', 'Be-Ar', 'Be-Mg', 'He-Be', 'Zn-He', 'Zn-Mg', 'Ne-Ar')
LEVELS = {'HF-3c': 'hf/minix', 'PBEh-3c': 'pbeh3c', 'B3LYP-3c': 'dft/sv(p)'}
NEAR = ('Br-F', 'Zn-C', 'Si-C', 'N-S', 'O-Cl', 'Co-Cu', 'Ni-Ge', 'V-Ga',
        'O-As', 'S-Fe', 'Cu-F', 'C-C')
STEP = .001
ISOLATED_STEP = .01
R0 = 1.8


def _case(pair, atom=0, step=0):
    z = [0., R0]
    z[atom] += step * STEP * param.BOHR
    return ';'.join(f'{x} 0 0 {r:.12f}' for x, r in zip(pair.split('-'), z)), 0, 0


def molecule(pair, r):
    left, right = pair.split('-')
    return gto.M(atom=f'{left} 0 0 0; {right} 0 0 {r}', spin=None, verbose=0,
                 basis={'default': [[0, [1., 1.]]]})


def isolated(root, pair, r, method, binary):
    root.mkdir(parents=True, exist_ok=True)
    left, right = pair.split('-')
    (root/'m.xyz').write_text(f'2\n\n{left} 0 0 0\n{right} 0 0 {r:.12f}\n')
    text = subprocess.check_output([binary, 'm.xyz', '-l', LEVELS[method], '-grad', '-v'],
                                   cwd=root, text=True, stderr=subprocess.STDOUT)
    (root/'calc.out').write_text(text)
    if 'normal termination of gCP' not in text:
        raise RuntimeError(f'gCP failed in {root}')
    en = float(re.search(r'\bEgcp:\s+(\S+)', text).group(1))
    rows = text.split('gradient: Ggcp')[-1].strip().splitlines()[:2]
    grad = np.array([line.split() for line in rows], dtype=float)
    np.testing.assert_allclose(grad[:, :2], 0, atol=1e-12)
    return [en, *grad[:, 2]]


def collect(root, orca_dir, data, reuse=False):
    orca_dir = orca_dir.resolve()
    full, series = {}, {}
    for name in PAIRS:
        rows = {}
        for i in (0, 1):
            for step in (0, -2, -1, 1, 2):
                if not step and i:
                    continue
                folder = root/f'{name}_{i}_{step}'
                case = _case(name, i, step)
                inp = deck('HF-3c', *case).replace(' VeryTightSCF', ' EnGrad VeryTightSCF')
                if not reuse:
                    folder.mkdir(parents=True)
                    (folder/'calc.inp').write_text(inp)
                    with (folder/'calc.out').open('w') as stream:
                        subprocess.run([orca_dir/'orca', 'calc.inp'], cwd=folder, check=True,
                                       stdout=stream, stderr=subprocess.STDOUT)
                if (folder/'calc.inp').read_text() != inp:
                    raise ValueError(f'input mismatch in {folder}')
                row = read(folder, 'HF-3c', case)
                rows[f'{i}_{step}'] = [row['total'], row['gcp']]
                if step == 0:
                    rows['dz'] = np.array(row['gradient'])[:, 2].tolist()
        rows['isolated'] = isolated(root/'single'/name, name, R0, 'HF-3c', orca_dir/'otool_gcp')
        full[name] = rows
    for method in LEVELS:
        for z in range(21, 37):
            for other, r in (('F', 1.85), ('Fe', 2.5)):
                pair = f'{ELEMENTS[z]}-{other}'
                key = f'{method}_{pair}'
                values = isolated(root/'single'/key, pair, r, method, orca_dir/'otool_gcp')
                series[key] = [r, *values]
    radial = {}
    for method in LEVELS:
        for pair in NEAR:
            key = f'{method}_{pair}'
            values = []
            for step in (0, -1, 1, -2, 2):
                folder = root/'radial'/f'{key}_{step}'
                r = 1.85 + step * ISOLATED_STEP * param.BOHR
                res = isolated(folder, pair, r, method, orca_dir/'otool_gcp')
                values.extend(res if not step else res[:1])
            radial[key] = values
    result = dict(program='ORCA 7.0.0', units='angstrom, Eh, Eh/bohr', step_bohr=STEP,
                  r0_angstrom=R0, fd=full, series=series,
                  radial_angstrom=1.85, radial_step_bohr=ISOLATED_STEP, radial=radial)
    data.write_text(json.dumps(result, indent=1, allow_nan=False)+'\n')


def fd(row):
    """Both total and gCP energies for each individual displacement."""
    def central(h):
        return np.array([(np.array(row[f'{i}_{h}']) - row[f'{i}_{-h}']) / (2*STEP*h)
                         for i in (0, 1)])

    return (4*central(1)-central(2))/3


def equal_decay(pair, method, r):
    """Change only the derivative integral when the scaled exponents are close.

    This diagnostic preserves the actual norm factors, the energy overlap
    and the distance prefactor. It is never used in the energy driver.
    """
    mol = molecule(pair, r)
    e, g = corrections(mol, method, True)['gcp']
    zi, zj = mol.atom_charges()
    n, m = sto._n(zi), sto._n(zj)
    a, b = sto._REFERENCE[[zi, zj]] * sto._ETA[method]
    p = (a+b)/2
    s, d = sto.overlap(r/param.BOHR, n, m, a, b)
    seq, deq = sto.overlap(r/param.BOHR, n, m, p, p)
    ratio = (a/p)**(n+.5) * (b/p)**(m+.5)
    alt = g[1, 2] - .5*e*(seq*deq*ratio/s-d)
    return g[1, 2], alt, abs(a-b)


def radial_comparisons(ref):
    for key, (_, gi, gj, em, ep, em2, ep2) in ref['radial'].items():
        method, pair = key.split('_')
        slope = (8*(ep-em)-(ep2-em2))/(12*ref['radial_step_bohr'])
        exact, alt, diff = equal_decay(pair, method, ref['radial_angstrom'])
        yield key, diff, gj, slope, exact, alt


def compare(data):
    ref = json.loads(data.read_text())
    print('pair    ORCA(sum dz)   ORCA-FD1   ORCA-FD2    sum(gCP dz)   ours gCP-FD')
    for pair, row in ref['fd'].items():
        total, gcp = fd(row).T
        dz = row['dz']
        e, g = corrections(molecule(pair, R0), 'HF-3c', True)['gcp']
        delta = np.max(np.abs(g[:, 2]-gcp))
        if abs(e-row['isolated'][0]) > 1e-8 or delta > 1e-7:
            raise AssertionError((pair, e, g[:, 2], gcp))
        values = sum(dz), *(dz-total), sum(row['isolated'][1:]), delta
        print(f'{pair:7s}', *(f'{x:12.4e}' for x in values))

    for method in LEVELS:
        errors = {}
        for key, (r, energy, gi, gj) in ref['series'].items():
            label, pair = key.split('_')
            if label != method:
                continue
            mol = molecule(pair, r)
            raw = _gcp(mol, *_spec(method)['gcp'], True)
            e, g = corrections(mol, method, True)['gcp']
            errors[pair] = [abs(raw['energy']-energy), abs(e-energy),
                            np.max(abs(raw['gradient'][:, 2]-[gi, gj])),
                            np.max(abs(g[:, 2]-[gi, gj]))]
        print(method, 'pairs', len(errors), 'max raw/adjusted E and dE/dz')
        for i in range(4):
            worst = max(errors, key=lambda p: errors[p][i])
            print(f'  {worst:7s} {errors[worst][i]:12.5e}')

    print('case                  |a-b|     ORCA-FD    ours-FD   eq-ORCA   branch-ORCA')
    for key, diff, gj, slope, exact, alt in radial_comparisons(ref):
        probe = alt if diff < .1 else exact
        print(f'{key:21s} {diff:8.5f} {gj-slope:10.3e} {exact-slope:10.3e} '
              f'{alt-gj:10.3e} {probe-gj:10.3e}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path)
    cli.add_argument('--orca-dir', type=Path)
    cli.add_argument('--reuse', action='store_true', help='read completed EnGrad cases')
    cli.add_argument('--data', type=Path, default=DATA)
    args = cli.parse_args()
    if args.run:
        if args.orca_dir is None:
            cli.error('--run requires --orca-dir')
        collect(args.run, args.orca_dir, args.data, args.reuse)
    compare(args.data)
