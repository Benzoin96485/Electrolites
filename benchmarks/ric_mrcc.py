"""RIC-MRCCSD against stored ORCA 7.0.0 energies and published curves.

The JSON file holds the CASSCF orbitals of each ORCA run in PySCF order,
and points of the F2 and N2 curves in the archive of Feldmann, Moerchen
and Reiher, doi:10.5281/zenodo.11366736 (CC-BY-4.0).

    python -m benchmarks.ric_mrcc [gpu] [curves] [flow]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import gto, mcscf, scf

from electrolites.ric_mrcc import ric_mrccsd

DATA = Path(__file__).with_name('data') / 'ric_mrcc_orca7.json'


def reference(case):
    """CASCI in the stored orbitals."""
    mol = gto.M(atom=case['atom'], unit='B', basis=case['basis'], spin=case['spin'], verbose=0)
    mc = mcscf.CASCI(scf.ROHF(mol), case['ncas'], case['nelecas'])
    mc.fix_spin_(ss=case['spin'] / 2 * (case['spin'] / 2 + 1))
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel(np.array(case['mo']))
    return mc


def curve_point(name, d):
    """Tight CASSCF(2,2) for F2 or CASSCF(10,8) for N2 in cc-pVDZ."""
    atom = name[0]
    mol = gto.M(atom=f'{atom} 0 0 0; {atom} 0 0 {d}', basis='cc-pvdz', verbose=0, symmetry=True)
    mf = scf.RHF(mol).set(level_shift=1, max_cycle=300).run()
    if name == 'F2':
        mc, count = mcscf.CASSCF(mf, 2, 2), {'A1g': 1, 'A1u': 1}
        skip = {'A1g': 2, 'A1u': 2, 'E1gx': 1, 'E1gy': 1, 'E1ux': 1, 'E1uy': 1}
    else:
        mc, count = mcscf.CASSCF(mf, 8, 10), {'A1g': 2, 'A1u': 2, 'E1gx': 1, 'E1gy': 1,
                                              'E1ux': 1, 'E1uy': 1}
        skip = {'A1g': 1, 'A1u': 1}
    mc.fix_spin_(ss=0)
    mo = mcscf.sort_mo_by_irrep(mc, mf.mo_coeff, count, skip)
    mc.run(mo, conv_tol=1e-11, conv_tol_grad=1e-6)
    return mc


if __name__ == '__main__':
    backend = 'gpu' if 'gpu' in sys.argv[1:] else 'cpu'
    data = json.loads(DATA.read_text())
    print(f'{"case":26s} {"nfrozen":>7s} {"s":>4s} {"E_c":>13s} {"E - E(ORCA)":>12s} '
          f'{"cycles":>6s} {"time":>6s}')
    for case in data['orca']:
        mc = reference(case)
        for calc in case['calculations']:
            t = time.perf_counter()
            r = ric_mrccsd(mc, s=calc['s'], nfrozen=calc['nfrozen'], conv_tol=1e-9,
                           max_cycle=100, backend=backend)
            t = time.perf_counter() - t
            print(f'{case["name"]:26s} {calc["nfrozen"]:7d} {calc["s"]:4.1f} {r.e_corr:13.8f} '
                  f'{r.e_tot - calc["e_tot"]:12.1e} {r.cycles:6d} {t:6.1f}'
                  + ('' if r.converged else ' not converged'), flush=True)
    if 'flow' in sys.argv[1:]:
        for case in data['orca']:
            if case['name'] not in ('H2O stretched CAS(4,4)', 'N2 1.8 A CAS(6,6)'):
                continue
            mc = reference(case)
            for s in (0., .1, .25, .5, 1., 2., 5., 20.):
                r = ric_mrccsd(mc, s=s, max_cycle=100, backend=backend)
                print(f'{case["name"]:26s} s = {s:5.2f}  E_c = {r.e_corr:.8f}  '
                      f'{r.cycles:3d} cycles  converged {r.converged}', flush=True)
    if 'curves' in sys.argv[1:]:
        for name, points in data['published'].items():
            for d, e in points:
                r = ric_mrccsd(curve_point(name, d), backend=backend)
                print(f'{name} {d:.3f}  E = {r.e_tot:.10f}  E - E(published) = '
                      f'{r.e_tot - e:.1e}', flush=True)
