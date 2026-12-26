"""Shieldings of H2CO divided over canonical orbitals against ORCA 7, from stored numbers.

    python benchmarks/orbital_shielding.py                    compare
    python benchmarks/orbital_shielding.py --extract DIR      read DIR/{hf,pbe0}/calc.{inp,out}

The ORCA input asks for %eprnmr LocOrbGBW "calc.gbw" PrintLevel 3.
ORCA counts the coordinates of the London phases from the origin of the input.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from pyscf import dft, gto

from electrolites import nmr

PATH = Path(__file__).parent/'data/orbital_shielding_orca7.json'


def extract(root):
    out = {}
    for name in ('hf', 'pbe0'):
        t = (Path(root)/name/'calc.inp').read_text().split('* xyz')[1].split('*')[0].splitlines()
        c = dict(atom='; '.join(x.strip() for x in t[1:] if x.strip()), nuclei={})
        text = (Path(root)/name/'calc.out').read_text()
        for block in re.split(r'\n Nucleus +', text)[1:]:
            m = re.search(r'Orientation: \n(.*?\n.*?\n.*?)\n', block)
            if m is None or 'Orbital contributions' not in block:
                continue
            axes = [[float(x) for x in q.split()[1:]] for q in m[1].splitlines()]

            def rows(title, skip):
                q = block.split(title)[1].splitlines()[1+skip:]
                res = []
                for x in q[1:]:
                    if not re.match(r' +\d', x):
                        break
                    res.append([float(y) for y in x.split()])
                return res
            c['nuclei'][str(int(re.match(r'\d+', block)[0]))] = dict(
                axes=axes, classes=rows('isotropic and anisotropic shielding', 1),
                orbitals=rows('Orbital contributions to the principal', 0),
                pairs=[x for x in rows('Orbital pair contributions', 0)
                       if x[0] < 8 and x[1] < 8])
        out[name] = c
    PATH.write_text(json.dumps(out).replace('], [', '],\n [')+'\n')


def compare():
    for name, c in json.loads(PATH.read_text()).items():
        mol = gto.M(atom=c['atom'], basis='def2-svp', verbose=0)
        mf = dft.RKS(mol, xc=name)
        mf.grids.atom_grid, mf.grids.prune = (120, 590), None
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
        r = nmr.orbital_shielding(mf, origin=(0, 0, 0))
        for atom, x in c['nuclei'].items():
            k, q = int(atom), np.array(x['axes'])

            def frame(t):
                return np.einsum('Bi,...Bm,mi->...i', q, t, q)
            ref = np.array(x['orbitals'])
            n = ref[:, 0].astype(int)
            here = np.hstack([frame(r['dia'][k]), frame(r['para_oo'][k]+r['para_ov'][k])])[n]
            pairs = np.array(x['pairs'])
            p = frame(r['pairs'][k])[tuple(pairs[:, :2].astype(int).T)]
            p[pairs[:, 0] != pairs[:, 1]] *= 2         # ORCA prints pq + qp
            cl = np.array(x['classes'])
            oo, ov = (np.trace(r[y][k], axis1=1, axis2=2)[n]/3 for y in ('para_oo', 'para_ov'))
            print(f'{name:5s} atom {atom}: orbitals {abs(here-ref[:, 1:7]).max():.4f}, '
                  f'oo and ov classes {abs(oo-cl[:, 3]).max():.4f} {abs(ov-cl[:, 5]).max():.4f}, '
                  f'pairs {abs(p-pairs[:, 8:11]).max():.4f} ppm')


if __name__ == '__main__':
    if '--extract' in sys.argv:
        extract(sys.argv[sys.argv.index('--extract')+1])
    compare()
