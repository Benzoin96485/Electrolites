"""Grid and displacement sensitivity of AgH/PBEh-3c static Raman tensors."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data.nist import BOHR

from benchmarks.composite_3c_raman import solve
from benchmarks.composite_3c_raman_orca import DATA as NATIVE, tasks
from benchmarks.minix_ecp_fd import run
from benchmarks.vibrations import cartesian
from electrolites._equilibrium_hessian import _overlap
from electrolites.composite_3c_raman import polarizability

DATA = NATIVE.with_name('composite_3c_raman_grid.json')
GRIDS = ((100, 434), (110, 770), (120, 1202))
MULT = (0, 1, -1, 2, -2, 4, -4)
MATCH = 'IntAcc 6.5 Z_GridXC 7 Z_IntAccXC 6.5'
DENSE = 'IntAcc 8 GridPruning 0 HGridReduced false Z_GridXC 7 Z_IntAccXC 8 Z_Tol 1e-10'


def slots(full):
    for k in MULT:
        yield str(k), .0025*k
    if full:
        for k in MULT[1:]:
            yield 'small'+str(k), .00025*k


def probes():
    base = next(inp for _, key, inp in tasks() if key == 'agh_pbeh')
    for name in ('standard', 'response', 'dense'):
        inp = base
        if name != 'standard':
            inp = base.replace('IntAcc 6.5', DENSE if name == 'dense' else MATCH)
            yield name, 'raman', inp
        text = inp.replace('Freq Raman ', '').replace('%scf ', '%elprop Polar 1 Tol 1e-11 end\n%scf ')
        for tag, h in slots(name != 'dense'):
            if name == 'response' and tag != '0' and not tag.startswith('small'):
                continue
            yield name, tag, text.replace('H .3 .1 1.61', f'H .3 .1 {1.61+h*BOHR:.14f}')


def native(root):
    base = json.loads(NATIVE.read_text())['cases']['agh_pbeh']
    out = {name: dict(alpha={}) for name in ('standard', 'response', 'dense')}
    out['standard']['derivative'] = cartesian(base)[1].tolist()
    out['standard']['activity'] = base['activity'][0]
    out['standard']['energy'] = base['energy']
    for name, tag, text in probes():
        folder = root/name/tag
        record = out[name]
        raw = (folder/'calc.out').read_text()
        if (text != (folder/'calc.inp').read_text() or 'Program Version 7.0.0' not in raw
                or 'ORCA TERMINATED NORMALLY' not in raw or 'SCF CONVERGED AFTER' not in raw
                or 'not fully converged' in raw or 'replacing 28 core electrons' not in raw
                or '5s3p2d1f' not in raw or '4s contracted to 2s' not in raw):
            raise ValueError(f'incomplete native AgH control in {folder}')
        if tag == 'raman':
            grad = (folder/'calc.hess').read_text().split('$polarizability_derivatives\n')[1]
            rows = [list(map(float, line.split())) for line in grad.splitlines()[1:7]]
            if len(rows) != 6 or 'RAMAN SPECTRUM' not in raw or 'exact 2el gradient' not in raw:
                raise ValueError(f'incomplete Raman control in {folder}')
            record['derivative'] = cartesian(dict(derivative=rows))[1].tolist()
            record['energy'] = float(raw.rsplit('FINAL SINGLE POINT ENERGY', 1)[1].split()[0])
            spectrum = raw.split('RAMAN SPECTRUM')[1]
            record['activity'] = float(re.search(r'^\s+5:\s+\S+\s+(\S+)', spectrum, re.M)[1])
        else:
            prop = (folder/'calc.property.txt').read_text().split('$SCF_Polarizability')[1]
            block = prop.split('&rawCartesian')[1].splitlines()[3:6]
            alpha = np.array([line.split()[1:] for line in block], float)
            if alpha.shape != (3, 3) or not np.allclose(alpha, alpha.T, atol=1.e-9, rtol=0):
                raise ValueError(f'invalid polarizability in {folder}')
            if tag == '0':
                energy = float(raw.rsplit('FINAL SINGLE POINT ENERGY', 1)[1].split()[0])
                if abs(record['energy']-energy) > 1.e-10:
                    raise ValueError(f'inconsistent reference in {folder}')
                record['input'] = text
                record['points'] = int(re.search(r'Total number of grid points\s+\.+\s+(\d+)', raw)[1])
            record['alpha'][tag] = alpha.tolist()
    return out


def trial(grid):
    mf = solve('agh_pbeh', level=grid)
    coords = mf.mol.atom_coords()
    state = dict(points=len(mf.grids.weights), level=grid, alpha={}, overlap=1.)
    if grid == GRIDS[0]:
        state['derivative'] = mf.raman_response()['derivative'][1].tolist()
    for tag, h in slots(grid == GRIDS[0]):
        xyz = coords.copy()
        xyz[1, 2] += h
        other = solve('agh_pbeh', level=grid, coords=xyz, dm=mf.make_rdm1()) if h else mf
        state['overlap'] = min(state['overlap'], _overlap(mf, other))
        state['alpha'][tag] = polarizability(other).tolist()
    return state


def differentiate(row):
    for prefix, scale in [('', .0025), ('small', .00025)]:
        if prefix+'1' not in row['alpha']:
            continue
        a = {k: np.asarray(row['alpha'][prefix+str(k)]) for k in MULT[1:]}
        for k in (2, 1):
            h = k*scale
            yield h, (8*(a[k]-a[-k])-(a[2*k]-a[-2*k]))/(12*h)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--data', type=Path, default=DATA)
    args = p.parse_args()
    if args.run:
        if args.orca:
            run(args.run, args.orca, args.jobs, tasks=probes())
        data = native(args.run)
        for grid in GRIDS:
            data[str(grid)] = trial(grid)
        args.data.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    for key, row in json.loads(args.data.read_text()).items():
        for h, derivative in differentiate(row):
            delta = None
            if 'derivative' in row:
                delta = abs(derivative-np.array(row['derivative'])[2]).max()
            print(key, h, derivative[0, 2], derivative[2, 2], delta)


if __name__ == '__main__':
    main()
