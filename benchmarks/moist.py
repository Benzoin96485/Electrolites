"""Recompute the stored ORCA 7 calculations with continuum and pressure models.

python benchmarks/moist.py [name ...]      (no ORCA installation is needed)
"""
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from electrolites import moist, pressure

DATA = Path(__file__).parent/'data'/'moist_orca7.json'
BOHR = .529177210903
#: dielectric constants that ORCA prints for its solvents
EPS = {'water': 78.355, 'toluene': 2.3741}
#: ORCA takes the square of the refractive index printed as 1.7764
EPS_INF = 1.776356


def model(case):
    """Continuum name, its arguments and the pressures of a stored input line."""
    name, eps, extra, load = None, None, {}, {}
    for word in case['keywords'].split():
        key, value = word.rstrip(')').split('(')
        if key in ('GOSTSHYP', 'PV'):
            load[key.lower()] = float(value.replace('GPa', ''))
            continue
        name, eps = key, EPS[value]
    if name == 'LPB':
        extra['kappa'] = .5*BOHR
    if name == 'NONLOCAL':
        extra.update(eps_inf=EPS_INF, correlation_length=20./BOHR)
    if name == 'SLIC':
        extra['slic'] = moist.SLIC_WATER
    return name, eps, extra, load


def main(names):
    data = json.loads(DATA.read_text())
    print(f"{'case':24s} {'points':>11s} {'d area':>9s} {'d volume':>9s} {'d model':>9s} "
          f"{'d energy':>9s} {'d gradient':>10s}")
    for key, case in data['cases'].items():
        if names and key not in names:
            continue
        mol = gto.M(atom=case['atoms'], basis=data['basis'], charge=case['charge'],
                    spin=case['multiplicity']-1, verbose=0)
        mf = scf.UHF(mol) if case['reference'] == 'UHF' else scf.RHF(mol)
        name, eps, extra, load = model(case)
        order = {110: 17, 170: 21, 194: 23}[case['points_per_atom']]
        scheme = 'ORCA7' if case['cavity'] == 'DROP' else None
        if name:
            mf = moist.attach(mf, name, eps, cavity=case['cavity'], scheme=scheme, lebedev_order=order,
                              point_potential=case['potential'] == 'point', **extra)
        if load:
            cavity = {} if name else dict(lebedev_order=order, scheme=scheme,
                                          surface_discretization_method=case['cavity'])
            mf = pressure.attach(mf, **load, **cavity)
        mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
        mf.kernel()
        g = mf.nuc_grad_method().kernel()
        surface = mf.with_solvent.surface if name else mf.with_pressure.surface
        extra = mf.scf_summary.get('e_solvent', 0.)
        extra += sum(mf.scf_summary.get(k, 0.) for k in ('e_pv', 'e_gostshyp'))
        d = [surface['area'].sum()-case['area'], surface.volume()-case['volume'],
             extra-case['moist_energy'], mf.e_tot-case['energy'],
             abs(g.ravel()-case['gradient']).max()]
        print(f"{key:24s} {len(surface['area']):5d}/{case['surface_points']:5d} "
              + ' '.join(f'{x:9.1e}' for x in d)+('' if mf.converged else '  NOT CONVERGED'),
              flush=True)


if __name__ == '__main__':
    np.set_printoptions(precision=8)
    main(sys.argv[1:])
