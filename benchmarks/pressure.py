"""Compare pV and GOSTSHYP with stored ORCA 7 results on the same iSwiG cavity.

python benchmarks/pressure.py [--points FILE.gostshyp CASE]
The optional file is a point list printed by ORCA for the named case.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import elements, radii

from electrolites.pressure import attach

DATA = Path(__file__).parent/'data'/'pressure_orca7.json'


def run(case):
    mol = gto.M(atom=[(a[0], a[1:]) for a in case['atoms']], basis='def2-svp',
                spin=case['spin'], verbose=0)
    if 'HF' in case['method']:
        mf = scf.UHF(mol) if case['spin'] else scf.RHF(mol)
    else:
        mf = (dft.UKS if case['spin'] else dft.RKS)(mol, xc=case['method'].lower())
        mf.grids.atom_grid, mf.grids.prune = (200, 770), None
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-7, 100
    if case.get('negative'):
        mf.level_shift = .3
    if case['cavity']:
        table = np.zeros(120)
        for symbol, r in case['radii'].items():
            table[elements.charge(symbol)] = r/radii.BOHR
        cavity = dict(radii_table=table, lebedev_order=17, surface_discretization_method='ISWIG')
        if case['eps']:
            mf = mf.PCM()
            for key, value in cavity.items():
                setattr(mf.with_solvent, key, value)
            mf.with_solvent.eps, cavity = case['eps'], {}
        mf = attach(mf, case['gostshyp'], case['pv'], **cavity)
    mf.kernel()
    assert mf.converged
    grad = mf.nuc_grad_method()
    if hasattr(grad, 'grid_response'):
        grad.grid_response = True
    return mf, grad.kernel()


def points(mf, name):
    """Largest deviations of area, g, f and energy from a printed point list."""
    rows = [x.split() for x in Path(name).read_text().splitlines() if not x.startswith('#')]
    a = np.array([x for x in rows if len(x) == 14 and x[0] != 'X'], float)
    model = mf.with_pressure
    s, info = model.surface, model.info
    xyz = s['grid_coords'][info['points']]
    print('  exponent    d(area)   rel.d(g)  rel.d(f)  d(energy)  ORCA switch  this switch')
    out = []
    for i, r in enumerate(xyz):
        k = np.argmin(np.linalg.norm(a[:, :3]-r, axis=1))
        if a[k, 7] == 0.:
            continue
        area = s['area'][info['points'][i]]
        plain = model.gostshyp*3.398930921743e-05*area/info['f'][i]
        out.append([a[k, 7], a[k, 3]-area, a[k, 8]/info['g'][i]-1., a[k, 9]/info['f'][i]-1.,
                    a[k, 11]-info['energy'][i], a[k, 10]/plain, info['amplitude'][i]/plain])
    out = np.array(sorted(out))
    wide = out[out[:, 0] < 1e3]
    print('  largest below 1e3', abs(wide[:, 1:6]-[0, 0, 0, 0, 1]).max(axis=0))
    print(out[out[:, 0] >= 1e3])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--points', nargs=2)
    parser.add_argument('--data', default=DATA)
    args = parser.parse_args()
    cases = json.loads(Path(args.data).read_text())['cases']
    if args.points:
        name, label = args.points
        points(run(cases[label])[0], name)
    else:
        print('case               E - E(ORCA)  E_GOSTSHYP    E_pV    max|dgrad|  negative')
        for label, case in cases.items():
            mf, g = run(case)
            row = [mf.e_tot-case['e_tot']]
            for key in ('e_gostshyp', 'e_pv'):
                value = mf.scf_summary.get(key, 0.)
                row.append(value-case[key] if case[key] is not None else 0.)
            row.append(abs(g-np.array(case['grad'])).max())
            print(f'{label:16s}'+' %12.2e'*4 % tuple(row),
                  mf.with_pressure.info.get('negative', 0) if case['cavity'] else 0, flush=True)
