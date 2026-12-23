"""CASSCF, SC-NEVPT2 and MP2 with C-PCM for formaldehyde against ORCA 7.0.0.

    python -m benchmarks.cas_pcm

The ORCA inputs and energies are stored in data/cas_pcm_orca7.json (the inputs
of the pi cases read hf.gbw, the orbitals of the matching mp2 case).  Both
programs use the same radii (C 2.040, O 1.824, H 1.320 Angstrom) and epsilon
function but different surface grids, so compare the solvation shifts.
"""
import json
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, mp, scf
from pyscf.solvent.pcm import PCM

from electrolites import cas_pcm

DATA = json.loads(Path(__file__).with_name('data').joinpath('cas_pcm_orca7.json').read_text())
GRIDS = ((17, 'SWIG'), (17, 'ISWIG'), (29, 'SWIG'), (29, 'ISWIG'), (41, 'ISWIG'))


def molecule(**kwargs):
    return gto.M(atom=DATA['atom'], basis=DATA['basis'], verbose=0, **kwargs)


def casscf(mf, nroots, solver=None):
    """Singlet CASSCF(2,2) with pi and pi* for one state, or the average of
    S0 and S1 (n to pi*) in CASSCF(4,3)."""
    mc = mcscf.CASSCF(mf, 2, 2) if nroots == 1 else mcscf.CASSCF(mf, 3, 4)
    if solver is not None:
        mc.fcisolver = solver
    mc.fix_spin_(ss=0)
    if nroots > 1:
        mc.state_average_([1 / nroots] * nroots)
    mc.conv_tol = 1e-11
    return mc


def start_orbitals(nroots):
    """Vacuum CASSCF orbitals from the selected irreps."""
    mol = molecule(symmetry='C2v')
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = casscf(mf, nroots, fci.direct_spin1.FCI(mol))
    active = {'B1': 2} if nroots == 1 else {'B1': 2, 'B2': 1}
    core = {'A1': 5, 'B2': 2} if nroots == 1 else {'A1': 5, 'B2': 1}
    mc.kernel(mc.sort_mo_by_irrep(active, core))
    return np.array(mc.mo_coeff)


def solvated(nroots, order, surface, mo):
    pcm = PCM(molecule())
    pcm.set(eps=DATA['eps'], lebedev_order=order, surface_discretization_method=surface)
    mf = scf.RHF(pcm.mol).PCM(pcm).run(conv_tol=1e-12)
    return mf, cas_pcm.SolvatedCAS(casscf(mf, nroots)).run(mo)


def main():
    ref = DATA['cases']
    vac = scf.RHF(molecule()).run(conv_tol=1e-12)
    zero = {'hf': vac.e_tot, 'mp2': mp.MP2(vac).kernel()[0]}
    orbitals = {n: start_orbitals(n) for n in (1, 2)}
    for n, key in ((1, 'pi'), (2, 'sa2')):
        mc = casscf(vac, n)
        mc.kernel(orbitals[n])
        zero[key] = np.atleast_1d(mc.e_states if n > 1 else mc.e_tot)
        print(f'vacuum {key}: difference from ORCA (Eh)', zero[key] - ref[f'{key}-vac']['states'])
        # an eps = 1 cavity gives access to the state-wise NEVPT2
        pcm = PCM(vac.mol)
        pcm.eps = 1.
        sol = cas_pcm.SolvatedCAS(casscf(vac, n), pcm).run(orbitals[n])
        zero[key + '-pt2'] = np.array([sol.nevpt2(i)['e_corr'] for i in range(n)])
        print('  SC-NEVPT2 difference', zero[key + '-pt2'] - ref[f'{key}-vac']['nevpt2'])

    a, b = ref['mp2-vac'], ref['mp2-cpcm']
    rows = [('ORCA', b['points'], b['scf'] - a['scf'],
             b['total'] - b['scf'] - a['total'] + a['scf'])]
    for key in ('pi', 'sa2'):
        a, b = ref[f'{key}-vac'], ref[f'{key}-cpcm']
        rows[0] += tuple(np.subtract(b['states'], a['states']))
        rows[0] += tuple(np.subtract(b['nevpt2'], a['nevpt2']))
    for order, surface in GRIDS:
        mf, one = solvated(1, order, surface, orbitals[1])
        two = solvated(2, order, surface, orbitals[2])[1]
        row = (f'{surface} {order}', len(one.charges), mf.e_tot - zero['hf'],
               cas_pcm.mp2_pte(mf)['e_corr'] - zero['mp2'])
        for key, sol in (('pi', one), ('sa2', two)):
            row += tuple(sol.e_states - zero[key])
            e2 = [sol.nevpt2(i)['e_corr'] for i in range(len(sol.e_states))]
            row += tuple(np.array(e2) - zero[key + '-pt2'])
        rows.append(row)
        print(f'{surface} {order}: polarization {mf.with_solvent.e:.6f} (HF) '
              f'{one.e_pol:.6f} (CASSCF) {two.e_pol:.6f} (average)')
    print('\nsolvation shifts, mEh')
    print('surface points  HF  MP2(c)  CAS S0  PT2 S0  SA S0  SA S1  PT2 S0  PT2 S1')
    for name, points, *values in rows:
        print(f'{name:9s} {points:5d}', *(f'{1e3 * x:8.3f}' for x in values))


if __name__ == '__main__':
    main()
