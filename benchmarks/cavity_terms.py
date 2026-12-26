"""Recompute the stored ORCA 7 data on ambiguous SvdW cavities, isodensity cavities and
nonelectrostatic terms.

python benchmarks/cavity_terms.py [cavities] [isodensity] [nonelectrostatic]
(no ORCA installation is needed)
"""
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from scipy.optimize import brentq

from electrolites import drop, moist, nonelectrostatic, pressure

DATA = Path(__file__).parent/'data'/'cavity_terms_orca7.json'


def cavities(cases):
    """Surface areas (bohr^2); 'solutions' is the largest number per anchor."""
    print(f"{'cavity':16s} {'points':>11s} {'solutions':>9s} {'ORCA area':>12s} {'ORCA7':>9s} "
          f"{'DROP':>9s} {'MOIST2':>9s}")
    for name, case in cases.items():
        out = []
        for scheme in ('ORCA7', 'DROP', 'MOIST2'):
            s = drop.build(case['centers'], case['radii'], 110, blend=(case['k'], 1., 0., 3.),
                           scheme=scheme)
            out.append(s['area'].sum()-case['area'])
            if scheme == 'ORCA7':
                n, most = len(s['area']), max(i.shape[1] for i, *_ in s._state['shares'])
        print(f"{name:16s} {n:5d}/{case['points']:5d} {most:9d} {case['area']:12.6f} "
              +' '.join(f'{x:9.1e}' for x in out), flush=True)


def isodensity(cases):
    print(f"{'case':6s} {'points':>9s} {'cycles':>6s} {'d energy':>9s} {'d gradient':>10s} "
          f"{'d area':>9s}")
    for name, case in cases.items():
        spin = case['multiplicity']-1
        mol = gto.M(atom=case['atoms'], charge=case['charge'], spin=spin, basis='def2-svp',
                    ecp={'I': 'def2-svp'} if 'I ' in case['atoms'] else {}, verbose=0)
        mf = (scf.UHF if spin else scf.RHF)(mol)
        grid = {'lebedev_order': 21, 'scheme': 'ORCA7', 'isovalue': case['isovalue']}
        if case['model']:
            mf = moist.attach(mf, case['model'], 78.355, cavity='ISODENSITY',
                              point_potential=True, **grid)
        if case['gostshyp'] or case['pv']:
            mf = pressure.attach(mf, case['gostshyp'], case['pv'], **({} if case['model'] else {
                'surface_discretization_method': 'ISODENSITY', **grid}))
        mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
        mf.kernel()
        g = mf.nuc_grad_method().kernel()
        s = (mf.with_solvent if case['model'] else mf.with_pressure).surface
        area = s['area'].sum()-case['area'] if case['area'] else np.nan
        print(f"{name:6s} {len(s['area']):4d}/{case['points'] or 0:4d} {mf.cycles:6d} "
              f"{mf.e_tot-case['energy']:9.1e} {abs(g.ravel()-case['gradient']).max():10.1e} "
              f"{area:9.1e}"+('' if mf.converged else '  NOT CONVERGED'), flush=True)


def terms(cases):
    """Single atoms in water; for other solvents the density is fitted to the H atom."""
    for solvent, atoms in cases['atoms'].items():
        def energy(symbol, density=None):
            mol = gto.M(atom=symbol, spin=None, verbose=0)
            return nonelectrostatic.solvation(mol, solvent, density=density)['energy']
        density = None if solvent == 'water' else brentq(
            lambda x: energy('H', x)-atoms['H'], 1e-4, .015, xtol=1e-14)
        print(f'{solvent:12s}', 'density from H: %.6f' % density if density else ' '*24,
              ' '.join(f'{k} {energy(k, density)-v:9.1e}' for k, v in atoms.items()))
    case = cases['water_molecule']
    out = nonelectrostatic.solvation(gto.M(atom=case['atoms'], verbose=0), gradient=True)
    print(f"water molecule: energy {out['energy']-case['energy']:.1e}, gradient "
          f"{abs(out['gradient'].ravel()-case['gradient']).max():.1e}")


if __name__ == '__main__':
    data = json.loads(DATA.read_text())
    run = {'cavities': cavities, 'isodensity': isodensity, 'nonelectrostatic': terms}
    for key in sys.argv[1:] or run:
        run[key](data[key])
