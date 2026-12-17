"""Frozen-core DF EOM-EE-CCSD versus independent CPU PySCF energy differences.

Reuse only geometries and state labels from the all-electron ORCA cases.
Run with --cpu to regenerate the displaced total energies in Eh.
"""
import argparse
import json

import numpy as np
from pyscf import df, gto, lib, scf
from pyscf.cc import dfccsd, dfuccsd, eom_rccsd, eom_uccsd

from benchmarks.eom_grad import DATA, run

FROZEN = dict(ch2_2=1, h2co_2=2, nh2_2=1, water_2=1)
FIT = 'cc-pv5z-ri'
ENERGIES = DATA.with_name('eom_grad_frozen_pyscf.json')
STEP = .002


def displaced(case, frozen, offset):
    mol = gto.M(atom=case['atom'], spin=case['spin'], charge=case['charge'],
                basis='cc-pvdz', verbose=0)
    coords = mol.atom_coords()
    coords[0, 2] += offset * STEP
    mol.set_geom_(coords, unit='Bohr')
    uhf = case['reference'] == 'UHF'
    mf = (scf.UHF if uhf else scf.RHF)(mol)
    mf.run(conv_tol=1e-12, conv_tol_grad=2e-10, max_cycle=240)
    if not mf.converged:
        opt = mf.newton().run(mf.mo_coeff, mf.mo_occ, conv_tol=1e-12, conv_tol_grad=1e-10)
        assert opt.converged
        mf.mo_coeff, mf.mo_occ, mf.mo_energy = opt.mo_coeff, opt.mo_occ, opt.mo_energy
        mf.e_tot, mf.converged = opt.e_tot, True
    mc = (dfuccsd.UCCSD if uhf else dfccsd.RCCSD)(mf, frozen=frozen)
    mc.with_df = df.DF(mol, auxbasis=FIT)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-13, 1e-11, 160
    eris = mc.ao2mo()
    mc.kernel(eris=eris)
    assert mc.converged
    eom = (eom_uccsd.EOMEESpinKeep if uhf else eom_rccsd.EOMEESinglet)(mc)
    imds = eom.make_imds(eris)
    diag = eom.get_diag(imds)
    if uhf:
        diag = diag[0]
    guess = eom.get_init_guess(9, False, diag)
    conv, w, vectors = lib.davidson_nosym1(
        lambda xs: [eom.matvec(v, imds) for v in xs], guess, diag,
        nroots=3, tol=1e-12, tol_residual=8e-10, lindep=1e-24,
        max_cycle=135, max_space=64, verbose=0)
    assert np.all(conv) and np.isrealobj(w) and np.min(np.diff(w)) > 1e-4
    assert max(np.linalg.norm(eom.matvec(v, imds) - e*v) for e, v in zip(w, vectors)) < 2e-9
    return float(mc.e_tot + w[case['index']])


def derivative(energies):
    mm, m, p, pp = energies
    return (8*(p-m) + mm-pp)/(12*STEP)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    cases = args.cases or FROZEN
    rows = json.loads(DATA.read_text())
    if args.cpu:
        data = {k: [displaced(rows[k], FROZEN[k], i) for i in (-2, -1, 1, 2)] for k in cases}
        print(json.dumps(data, indent=2))
    else:
        data = json.loads(ENERGIES.read_text())
        for k in cases:
            result, _ = run(rows[k], FIT, frozen=FROZEN[k])
            g = result.gradient[0, 2]
            ref = derivative(data[k])
            print(k, 'gradient', g, 'PySCF', ref, 'error', abs(g-ref))
            assert abs(g-ref) < 1e-7 and abs(result.density_error) < 1e-8
        print('all passed')
