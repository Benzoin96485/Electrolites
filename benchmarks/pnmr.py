"""Paramagnetic shieldings against ORCA 7 (orca_pnmr), from stored numbers.

    python benchmarks/pnmr.py                       compare with the stored results
    python benchmarks/pnmr.py --extract DIR         store the results of ORCA runs again

DIR/NAME holds calc.pnmr.inp and pnmr.out (``orca_pnmr calc -i -v``) and, for the
molecules, the calc.inp and calc.out of the run that made the tensors.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from pyscf import dft, gto

from electrolites import pnmr

PATH = Path(__file__).parent/'data/pnmr_orca7.json'
PFAC_H, G_H = 533.55139537, 5.58569468                    # MHz bohr^3 and g of the proton


def numbers(lines):
    return [[float(x) for x in re.findall(r'-?\d+\.\d+', q)] for q in lines]


def extract(root):
    out = {}
    for d in sorted(Path(root).iterdir()):
        lines = [x.split('#')[0].strip() for x in (d/'calc.pnmr.inp').read_text().splitlines()]
        it = iter([x for x in lines if x])

        def tensor():
            return [[float(x) for x in next(it).split()] for _ in range(3)]
        c = dict(spin=(int(next(it))-1)/2)
        lo, hi, step = (float(next(it)) for _ in range(3))
        c['temperature'] = list(np.arange(lo, hi+.5*step, step))
        c['g'] = tensor() if int(next(it)) else None
        c['d'] = tensor() if int(next(it)) else None
        c['atoms'], c['g_N'], c['A'] = [], [], []
        for _ in range(int(next(it))):
            c['atoms'].append(next(it))
            c['g_N'].append(float(next(it))/PFAC_H*G_H)
            c['A'].append(tensor())
        blocks = (d/'pnmr.out').read_text().split('Temperature: ')[1:]
        c['Z'], c['sigma'], c['iso'] = [], [], []
        for b in blocks:
            q = b.splitlines()
            k = next(i for i, x in enumerate(q) if 'Z matrix' in x)
            c['Z'].append(numbers(q[k+2:k+5]))
            k = next(i for i, x in enumerate(q) if x.startswith('Nucleus'))+2
            rows = [numbers(q[k+4*n:k+4*n+3]) for n in range(len(c['atoms']))]
            c['iso'].append([r[1][0] for r in rows])
            c['sigma'].append([[r[0], r[1][1:], r[2]] for r in rows])
        if (d/'calc.inp').exists():
            t = (d/'calc.inp').read_text().split('* xyz')[1].split('*')[0].splitlines()
            c['atom'] = '; '.join(x.strip() for x in t[1:] if x.strip())
            orb = re.findall(r'Nucleus\s+(\d+)[A-Z][a-z]?\s*:\n.*?Total shielding tensor \(ppm\): \n'
                             r'(.*?\n.*?\n.*?)\n', (d/'calc.out').read_text(), re.S)
            c['orbital'] = {a: numbers(x.splitlines()) for a, x in orb}
        out[d.name] = c
    PATH.write_text(json.dumps(out, indent=1)+'\n')


def compare():
    for name, c in json.loads(PATH.read_text()).items():
        r = pnmr.from_tensors(c['A'], c['g_N'], c['temperature'], c['spin'], g=c['g'], d=c['d'])
        ref = np.array(c['sigma'])
        scale = np.vdot(ref, r.spin)/np.vdot(ref, ref)
        print(f"{name}: S = {c['spin']}, T = {c['temperature']} K, tensors of ORCA")
        print(f"  Z {abs(r.dyadic-c['Z']).max():.1e}, common factor - 1 = {scale-1:.1e}, "
              f"rest {abs(r.spin/scale-ref).max():.1e} ppm (values up to {abs(ref).max():.0f})")
        if 'atom' not in c:
            continue
        mol = gto.M(atom=c['atom'], basis='def2-tzvp', spin=int(2*c['spin']), verbose=0)
        mf = dft.UKS(mol, xc='pbe0')
        mf.grids.atom_grid, mf.grids.prune = (120, 590), None
        mf.run(conv_tol=1e-11, conv_tol_grad=1e-7)
        s = pnmr.shielding(mf, temperature=c['temperature'],
                           zfs_options=dict(spin_spin='direct', formula='pederson-khanna'))
        print('  own tensors: atom, orbital, contact, pseudocontact, spin | ORCA spin | '
              'largest deviation of the orbital and the spin tensor')
        for k, atom in enumerate(c['atoms']):
            n = int(re.match(r'\d+', atom)[0])

            def iso(x):
                return np.trace(x)/3
            print(f'  {atom:3s} {iso(s.orbital[n]):9.3f} {iso(s.contact[0, n]):11.3f} '
                  f'{iso(s.pseudocontact[0, n]):8.3f} {iso(s.spin[0, n]):11.3f} | '
                  f"{c['iso'][0][k]:11.3f} | {abs(s.orbital[n]-c['orbital'][str(n)]).max():.4f} "
                  f'{abs(s.spin[0, n]-ref[0, k]).max():.3f}')


if __name__ == '__main__':
    if '--extract' in sys.argv:
        extract(sys.argv[sys.argv.index('--extract')+1])
    compare()
