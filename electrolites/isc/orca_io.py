"""Readers for the ORCA files a spin-crossing calculation exchanges: the
``.hess`` Hessian file and the ``.engrad`` energy-and-gradient file.

They let the vibrational analysis (:mod:`electrolites.isc.seam`) and the
kinetics run on ORCA data, which is how they are checked against SPINKS'
published examples.
"""
import re

import numpy as np

_FLOAT = re.compile(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?')


def _floats(line):
    return [float(x.replace('D', 'E').replace('d', 'e'))
            for x in _FLOAT.findall(line)]


def _blocks(path):
    blocks, name = {}, None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith('$'):
                name = s[1:].split()[0].lower() if len(s) > 1 else None
                if name == 'end':
                    break
                blocks[name] = []
            elif name is not None and s and not s.startswith('#'):
                blocks[name].append(s)
    return blocks


def _matrix(lines):
    """ORCA's column-blocked square (or 3N x M) matrix: a dimension line,
    then blocks of a column-index header and rows 'i  v v v ...'."""
    head = lines[0].split()
    nrow = int(head[0])
    ncol = int(head[1]) if len(head) > 1 else nrow
    mat = np.zeros((nrow, ncol))
    cols = None
    for line in lines[1:]:
        parts = line.split()
        if all(re.fullmatch(r'\d+', p) for p in parts):
            cols = [int(p) for p in parts]
            continue
        row = int(parts[0])
        vals = [float(p.replace('D', 'E')) for p in parts[1:]]
        mat[row, cols[:len(vals)]] = vals
    return mat


def read_hess(path):
    """An ORCA ``.hess`` file: ``{'hessian': (3N, 3N) Eh/bohr^2,
    'symbols', 'masses' (amu), 'coords' (bohr), 'frequencies' (cm-1, the
    file's own, ORCA's projection), 'energy'}`` -- whichever are present."""
    blk = _blocks(path)
    out = {}
    if 'hessian' in blk:
        h = _matrix(blk['hessian'])
        out['hessian'] = 0.5 * (h + h.T)
    if 'atoms' in blk:
        n = int(blk['atoms'][0])
        sym, mass, xyz = [], [], []
        for line in blk['atoms'][1:n + 1]:
            parts = line.split()
            sym.append(parts[0])
            mass.append(float(parts[1]))
            xyz.append([float(v) for v in parts[2:5]])
        out['symbols'], out['masses'] = sym, np.array(mass)
        out['coords'] = np.array(xyz)
    if 'vibrational_frequencies' in blk:
        lines = blk['vibrational_frequencies']
        n = int(lines[0])
        out['frequencies'] = np.array([_floats(l)[1] for l in lines[1:n + 1]])
    if 'act_energy' in blk and blk['act_energy']:
        out['energy'] = _floats(blk['act_energy'][0])[0]
    return out


def read_engrad(path):
    """An ORCA ``.engrad`` file: ``{'energy': Eh, 'gradient': (N, 3)
    Eh/bohr, 'numbers', 'coords' (N, 3) bohr}``."""
    with open(path) as f:
        vals = [l.strip() for l in f if l.strip() and not l.lstrip().startswith('#')]
    n = int(vals[0])
    energy = float(vals[1])
    grad = np.array([float(v) for v in vals[2:2 + 3 * n]]).reshape(n, 3)
    rows = [l.split() for l in vals[2 + 3 * n:2 + 4 * n]]
    out = {'energy': energy, 'gradient': grad}
    if len(rows) == n:
        out['numbers'] = np.array([int(r[0]) for r in rows])
        out['coords'] = np.array([[float(v) for v in r[1:4]] for r in rows])
    return out


def read_soc_elements(path):
    """ORCA's 'NONZERO SOC MATRIX ELEMENTS (cm**-1)' table (CASSCF/NEVPT2
    + SOC QDPT): a list of ((block, root, S, Ms) bra, (block, root, S, Ms)
    ket, complex value in cm-1), the last table in the file."""
    tables, cur = [], None
    with open(path) as f:
        for line in f:
            if 'NONZERO SOC MATRIX ELEMENTS' in line:
                cur = []
                tables.append(cur)
                continue
            if cur is None:
                continue
            parts = line.split()
            if len(parts) == 10:
                try:
                    b = (int(parts[0]), int(parts[1]), float(parts[2]), float(parts[3]))
                    k = (int(parts[4]), int(parts[5]), float(parts[6]), float(parts[7]))
                    cur.append((b, k, complex(float(parts[8]), float(parts[9]))))
                    continue
                except ValueError:
                    pass
            if cur and not line.strip():
                cur = None
    return tables[-1] if tables else []
