"""NMR line positions against orca_nmrspectrum of ORCA 7, from stored numbers.

    python benchmarks/nmr_spectrum.py                       compare
    python benchmarks/nmr_spectrum.py --extract DIR         read DIR/NAME.{spec,property.txt}

ORCA prints shifts with two decimals. The runs therefore use a spectrometer of 1 MHz
(1 ppm = 1 Hz for protons) and property files whose shieldings were set to
1000 (sigma - reference); this is the 1H spectrum at 1 GHz. ab and abc have invented numbers.
With 1 MHz the isotopes are so close that ORCA's complete I.I of 1H, 13C and 19F shifts the
lines of vf by several Hz. The secular term used here has no such shift.
"""
import json
import re
import sys
from functools import reduce
from itertools import combinations
from pathlib import Path

import numpy as np

from electrolites.nmr_spectrum import simulate

PATH = Path(__file__).parent/'data/nmr_spectrum_orca7.json'
CASES = {'ab': (), 'abc': (), 'mecho': (), 'vf': (), 'mecho_eq': ((4, 5, 6),),
         'meoh_eq': ((2, 3, 4),)}
GYRO = {'H': 1., 'C': 1.4048236/5.58569468, 'F': 5.257736/5.58569468}


def extract(root):
    out, root = {}, Path(root)
    for name in CASES:
        prop = (root/f"{name.split('_')[0]}.property.txt").read_text()
        spec = (root/f'{name}.spec').read_text()
        shift = prop.split('$SCF_Chemical_Shift')[1].split('$End')[0]
        nuc = [int(x) for x in re.findall(r'&NUC .*?\]\s+(\d+)', shift)]
        z = [int(x) for x in re.findall(r'&Elems .*?\]\s+(\d+)', shift)]
        sigma = [float(x) for x in re.findall(r'&siso .*?\]\s+(\S+)', shift)]
        ssc = prop.split('$SCF_Spin_Spin_Coupling')[1].split('$End')[0]
        info = ssc.split('&pairsInfo')[1].split('&pairsDistances')[0]
        pairs = [[int(x) for x in q.split()[1:4:2]]
                 for q in info.splitlines() if len(q.split()) == 5]
        j = [float(q.split()[1]) for q in ssc.split('&pairsTotalSSCIso')[1].splitlines()
             if re.match(r'\d+ +-?\d\.\d+e', q)]
        lines = {}
        for b in re.split(r'NMR Peaks for atom type', spec)[1:]:
            ref = float(re.search(r'ref value\s+(\S+)', b)[1])
            rows = re.findall(r'^ +(\d+) +(-?\d+\.\d+) +(\d+\.\d+) *$', b, re.M)
            if rows:
                lines[{1: 'H', 6: 'C', 9: 'F'}[int(b.split(',')[0])]] = dict(
                    reference=ref, rows=[[int(a), float(x), float(w)] for a, x, w in rows])
        out[name] = dict(atoms=nuc, symbols=[{1: 'H', 6: 'C', 9: 'F'}[x] for x in z],
                         sigma=sigma, pairs=pairs, J=j, lines=lines)
    PATH.write_text(json.dumps(out).replace('}, "', '},\n "')+'\n')


def local_lines(k, nu, j, transverse, cut=1.):
    """Transitions that flip spin k in the cluster of k and the spins coupled to it."""
    idx = [k]+[i for i in range(len(nu)) if i != k and abs(j[k, i]) > cut]
    n, one = len(idx), np.eye(2)
    s = np.array([[[0, .5], [.5, 0]], [[0, -.5j], [.5j, 0]], [[.5, 0], [0, -.5]]])
    ops = [[reduce(np.kron, [one]*i+[x]+[one]*(n-1-i)) for x in s] for i in range(n)]
    h = sum(nu[a]*o[2] for a, o in zip(idx, ops)).astype(complex)
    for a, b in combinations(range(n), 2):
        h += j[idx[a], idx[b]]*sum(w*(x @ y) for w, x, y in
                                   zip((transverse, transverse, 1), ops[a], ops[b]))
    e, c = np.linalg.eigh(h)
    labels = abs(c).argmax(axis=0)
    if len(np.unique(labels)) != len(e):
        raise ValueError('local peak assignment is ambiguous for mixed spin states')
    level = np.empty(len(e))
    level[labels] = e
    return level[:len(e)//2]-level[len(e)//2:]


def distance(orca, lines):
    """Largest distance of a line of ORCA to the nearest one here; ORCA adds up neighbours."""
    return abs(np.subtract.outer(orca, np.asarray(lines))).min(axis=1).max()


def compare():
    print('largest distance of line positions in Hz, ORCA against:')
    print('  case      nucleus  this work  local cluster  with half the flip-flop term')
    for name, c in json.loads(PATH.read_text()).items():
        n, at = len(c['sigma']), {a: i for i, a in enumerate(c['atoms'])}
        j = np.zeros((n, n))
        for (a, b), x in zip(c['pairs'], c['J']):
            j[at[a], at[b]] = j[at[b], at[a]] = x
        groups = [[at[a] for a in g] for g in CASES[name]]
        ref = {x: v['reference'] for x, v in c['lines'].items()}
        nu = np.array([(1e6+ref[x]-s)*GYRO[x] for x, s in zip(c['symbols'], c['sigma'])])
        for x, v in c['lines'].items():
            orca = np.array(v['rows'])
            sigma = np.array(c['sigma'])-ref[x]
            r = simulate(c['symbols'], sigma, j, x, frequency=1., equivalent=groups,
                         coupled=set(c['symbols']), min_coupling=1., merge=1e-3, threshold=.01)
            row = f'  {name:9s} {x:7s} {distance(orca[:, 1], r.shift)*GYRO[x]:10.3f}'
            if not groups:
                for t in (1., .5):
                    pos = np.concatenate([local_lines(k, nu, j, t) for k in range(n)
                                          if c['symbols'][k] == x])/GYRO[x]-1e6
                    row += f'{distance(orca[:, 1], pos)*GYRO[x]:15.3f}'
            print(row)
    print('ab, proton lines and intensities: this work', end=' ')
    c = json.loads(PATH.read_text())['ab']
    r = simulate('HHHH', np.array(c['sigma'])-c['lines']['H']['reference'], {(0, 1): c['J'][0]},
                 frequency=1.)
    print(np.c_[r.shift, r.intensity][:4].round(3).tolist(), '\n   ORCA',
          [x[1:] for x in c['lines']['H']['rows'][:4]])


if __name__ == '__main__':
    if '--extract' in sys.argv:
        extract(sys.argv[sys.argv.index('--extract')+1])
    compare()
