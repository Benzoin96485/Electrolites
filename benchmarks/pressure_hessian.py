"""Static pressure Hessians against displaced SCFs and ORCA 7 EnGrad.

python -m benchmarks.pressure_hessian --case water_pv_only --full
python -m benchmarks.pressure_hessian --case water_pv_only --gpu
python -m benchmarks.pressure_hessian --case water_pv_only --orca /scratch/new-directory

The last command runs ORCA from ORCA_PATH and writes the inputs and raw
outputs to the named directory. --read-orca reuses these outputs.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import elements, nist

from benchmarks.pressure import DATA
from electrolites._population import host
from electrolites.pressure import AREA_WINDOW, attach

CASES = json.loads(DATA.read_text())['cases']
STEPS = (.002, .001)


def run(case, delta=None, gpu=False, surface='ISWIG', suppress=False):
    """Fresh SCF and analytic moving-grid gradient in each geometry."""
    mol = gto.M(atom=[(a[0], a[1:]) for a in case['atoms']], basis='def2-svp',
                spin=case['spin'], verbose=0)
    if delta is not None:
        mol.set_geom_(mol.atom_coords()+delta, unit='Bohr')
    if 'HF' in case['method']:
        mf = scf.HF(mol)
    else:
        mf = dft.KS(mol, xc=case['method'].lower())
        mf.grids.atom_grid, mf.grids.prune = (50, 194), None
        mf.small_rho_cutoff = 0
    if gpu:
        mf = mf.to_gpu()
    table = np.zeros(120)
    for symbol, radius in case['radii'].items():
        table[elements.charge(symbol)] = radius/nist.BOHR
    settings = dict(radii_table=table, lebedev_order=17, surface_discretization_method=surface)
    if surface == 'DROP':
        settings['scheme'] = 'ORCA7'
    if case['eps']:
        if surface == 'DROP':
            raise ValueError('no DROP solvent Hessian')
        mf = mf.PCM()
        for key, value in settings.items():
            setattr(mf.with_solvent, key, value)
        mf.with_solvent.eps, settings = case['eps'], {}
    mf = attach(mf, case['gostshyp'], case['pv'], suppress_negative=suppress, **settings)
    if case['negative']:
        mf.level_shift = .3
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, 2.e-10, 200
    if gpu:
        mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-9
    mf.conv_tol_cpscf = 1.e-10
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    grad = mf.nuc_grad_method()
    if hasattr(grad, 'grid_response'):
        grad.grid_response = True
    return mf, host(grad.kernel())


def orca_gradient(folder, name, shift, execute, surface):
    """Use the stored parent input, changing only the y coordinate of H1."""
    prefix = 'orca-drop' if surface == 'DROP' else 'orca'
    path = folder/f'{prefix}-{name}-{shift}'
    if execute:
        path.mkdir(parents=True, exist_ok=False)
        text = CASES[name]['input'].splitlines()
        if surface == 'DROP':
            # ORCA 7.0.0 defaults to SvdW-DROP without a sphere keyword.
            text[0] = text[0].replace(' ISWIG ', ' ')
        if shift:
            row = text[-3].split()
            if row[0] != 'H':
                raise ValueError('expected H1 as penultimate atom')
            row[2] = f'{float(row[2])+shift*nist.BOHR:.15f}'
            text[-3] = ' '.join(row)
        else:
            text[0] = text[0].replace('EnGrad', 'Freq')
        (path/'run.inp').write_text('\n'.join(text)+'\n')
        exe = Path(os.environ['ORCA_PATH'])/'orca'
        with (path/'run.out').open('w') as log:
            subprocess.run([exe, 'run.inp'], cwd=path, stdout=log, stderr=subprocess.STDOUT,
                           check=bool(shift))
    output = (path/'run.out').read_text()
    if not shift:
        for line in output.splitlines():
            if 'analytical frequencies' in line:
                print(line)
                return
        print('ORCA Freq output', path/'run.out')
        return
    if 'ORCA TERMINATED NORMALLY' not in output:
        raise RuntimeError(f'ORCA failed at {path}')
    fields = [line for line in (path/'run.engrad').read_text().splitlines()
              if line.strip() and not line.startswith('#')]
    n = int(fields[0])
    return np.asarray(fields[2:2+3*n], float).reshape(n, 3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', default='water_pv_only', choices=[k for k, c in CASES.items()
                                                                if c['cavity']])
    p.add_argument('--surface', choices=('ISWIG', 'SWIG', 'DROP'), default='ISWIG')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--suppress', action='store_true')
    p.add_argument('--full', action='store_true', help='check all 3N gradient columns')
    p.add_argument('--steps', nargs='+', type=float, default=STEPS,
                   help='steps in bohr for the local energy and gradient differences')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--orca', type=Path)
    group.add_argument('--read-orca', type=Path)
    args = p.parse_args()
    case = CASES[args.case]
    logs = args.orca or args.read_orca
    if not all(np.isfinite(t) and t > 0. for t in args.steps):
        p.error('positive finite steps are required')
    if logs and (args.surface == 'SWIG' or args.suppress):
        p.error('the ORCA inputs require ISWIG or DROP and retained negative amplitudes')

    def compute(delta=None):
        return run(case, delta, args.gpu, args.surface, args.suppress)

    def counts(mf):
        area = mf.with_pressure.surface['area']
        return len(area), np.count_nonzero(area > AREA_WINDOW[0]), np.count_nonzero(
            area >= AREA_WINDOW[1])

    mf, grad = compute()
    start = perf_counter()
    obj = mf.Hessian()
    h = obj.kernel()
    print(args.case, args.surface, 'GPU' if args.gpu else 'CPU', 'E', mf.e_tot,
          'Hessian time (s)', round(perf_counter()-start, 3))
    print('max |CPHF/CPKS residual| (Eh/bohr)', obj.response_residual)
    print('max |H|, |explicit pressure|, |H-H.T|, |sum_atoms H|',
          abs(h).max(), abs(obj.de_pressure).max(), abs(h-h.transpose(1, 0, 3, 2)).max(),
          abs(h.sum(axis=0)).max())
    print('surface, active, fully switched-on points', *counts(mf))
    for step in args.steps:
        selections = []
        errors = []
        for i, x in np.ndindex(grad.shape) if args.full else [(1, 1)]:
            delta = np.zeros_like(grad)
            delta[i, x] = step
            (a, ga), (b, gb) = compute(delta), compute(-delta)
            selections.extend([counts(a), counts(b)])
            column = (ga-gb)/(2*step)
            curvature = (a.e_tot-2*mf.e_tot+b.e_tot)/step**2
            errors.append((abs(column-h[i, :, x]).max(), abs(curvature-h[i, i, x, x])))
        print(f'step {step:g} bohr, max gradient FD and energy FD errors', *np.max(errors, axis=0))
        print('point counts at displaced geometries', np.unique(selections, axis=0).tolist())
    if logs:
        orca_gradient(logs, args.case, 0., bool(args.orca), args.surface)
        slopes = []
        for step in STEPS:
            up, down = (orca_gradient(logs, args.case, t, bool(args.orca), args.surface)
                        for t in (step, -step))
            slopes.append((up-down)/(2*step))
            print('ORCA EnGrad', step, abs(slopes[-1]-h[1, :, 1]).max())
        print('ORCA extrapolated', abs((4*slopes[1]-slopes[0])/3-h[1, :, 1]).max())


if __name__ == '__main__':
    main()
