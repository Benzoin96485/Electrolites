"""ΔSCF with MOM/IMOM and state tracking on the GPU
(``electrolites.delta_scf``; roadmap M1 first-queue item 6):

1. against PySCF on the host, from the same orbitals and occupation:
   PySCF's ``scf.addons.mom_occ`` (IMOM) for UHF water HOMO->LUMO (alpha),
   UKS-B3LYP water, UHF CuCl2 (S=1/2) beta HOMO-4 -> LUMO (Cl sigma ->
   Cu 3d LMCT), UKS-B3LYP alanine dipeptide (22 atoms; timing); a host
   get_occ for the
   closed-shell RHF double excitation of formaldehyde (n^2 -> pi*^2);
   energies to 1e-8 Eh (HF) and 1e-7 Eh (KS); the same occupations;
2. against ORCA 6.1.1 ``DeltaSCF`` (UHF/def2-SVP, VeryTightSCF, from the
   ground-state orbitals, ``AlphaConf 0,1`` / ``BetaConf 0,1,1,1,1,1``): water and
   CuCl2 (S=1/2);
3. state diagnostics: MOM and IMOM reach the same state; without MOM the
   same guess collapses to the ground state; the excited determinant is
   orthogonal to the ground state; ``collapsed`` flags a collapsed run;
4. spin purification (water, B3LYP): <S^2> about 1 (mixed) and 2 (triplet),
   E_S = 2 E_mixed - E_T, triplet ΔSCF = the aufbau ground state of the
   triplet;
5. analytic ΔSCF gradient (UHF water, the SCF gradient code on the non-aufbau
   occupation) against central differences of tracked IMOM energies;
6. tracking formaldehyde n -> pi* (UKS) along the C=O stretch: the
   determinant overlap between neighbouring points stays near 1 and
   omega varies smoothly.

    python tests/test_delta_scf.py
"""
import os
import sys
import time

import numpy as np
import cupy as cp

import electrolites
electrolites.enable('delta_scf')

from pyscf import gto, scf as cscf, dft as cdft                 # noqa: E402
from gpu4pyscf import scf, dft                                   # noqa: E402
from electrolites import delta_scf as D                         # noqa: E402

MOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                    'benchmarks', 'molecules', '')
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
H2CO = 'C 0 0 -0.5296; O 0 0 0.6741; H 0 0.9373 -1.1189; H 0 -0.9373 -1.1189'
fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:60s} {detail}', flush=True)


def ground(mf, tight=True):
    mf.conv_tol = 1e-12 if tight else 1e-10
    mf.conv_tol_grad = 3e-7 if tight else None
    mf.direct_scf = False
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        # CuCl2 UHF: settle with a level shift, finish unshifted
        mf.level_shift = .25
        mf.kernel(dm0=mf.make_rdm1())
        mf.level_shift = 0
        mf.kernel(dm0=mf.make_rdm1())
    assert mf.converged
    return mf


def host_imom(mf_cpu, mo0, occ0, conv_tol=1e-12, level_shift=0, grad=1e-7):
    """PySCF reference: IMOM (``scf.addons.mom_occ``) from the same
    orbitals and occupation."""
    mf_cpu.level_shift = level_shift
    mf_cpu.conv_tol = conv_tol
    mf_cpu.conv_tol_grad = grad
    mf_cpu.max_cycle = 200
    mf_cpu = cscf.addons.mom_occ(mf_cpu, mo0, occ0)
    dm0 = mf_cpu.make_rdm1(mo0, occ0)
    mf_cpu.kernel(dm0=dm0)
    return mf_cpu


def host_rhf_imom(mf_cpu, mo0, occ0, conv_tol=1e-12, level_shift=0,
                  grad=1e-7):
    """host IMOM for a closed-shell (2/0) RHF occupation (PySCF's mom_occ
    fills restricted orbitals with 1)."""
    s = mf_cpu.get_ovlp()
    ref = mo0[:, occ0 > 0]
    n = ref.shape[1]

    def get_occ(mo_energy=None, mo_coeff=None):
        o = ref.T @ s @ mo_coeff
        p = (o * o).sum(axis=0)
        occ = np.zeros(mo_coeff.shape[1])
        occ[np.argsort(-p)[:n]] = 2.
        return occ
    mf_cpu.get_occ = get_occ
    mf_cpu.conv_tol = conv_tol
    mf_cpu.conv_tol_grad = grad
    mf_cpu.max_cycle = 200
    mf_cpu.kernel(dm0=mf_cpu.make_rdm1(mo0, occ0))
    return mf_cpu


def check_cpu(label, mf_g, excitations, mf_cpu, tol, rhf=False,
              level_shift=0, grad=1e-7):
    t = time.perf_counter()
    res = D.excite(mf_g, excitations, conv_tol=1e-12, conv_tol_grad=grad,
                   max_cycle=200, level_shift=level_shift, verbose=0)
    tg = time.perf_counter() - t
    occ0 = cp.asnumpy(D.excited_occupation(mf_g, excitations))
    mo0 = cp.asnumpy(cp.asarray(mf_g.mo_coeff))
    t = time.perf_counter()
    ref = (host_rhf_imom if rhf else host_imom)(mf_cpu, mo0, occ0,
                                                level_shift=level_shift,
                                                grad=grad)
    tc = time.perf_counter() - t
    de = res['e_tot'] - ref.e_tot
    same = np.array_equal(cp.asnumpy(res['mf'].mo_occ) > 0,
                          np.asarray(ref.mo_occ) > 0)
    report(f'{label}: ΔSCF vs PySCF host IMOM',
           res['converged'] and ref.converged and abs(de) < tol and same,
           f'omega {res["omega_ev"]:.4f} eV, dE {de:+.1e}, same occ {same} '
           f'(GPU {tg:.1f} s, host {tc:.1f} s; converged '
           f'{res["converged"]}/{ref.converged})')
    # orthogonal by symmetry (water, formaldehyde); without symmetry the
    # relaxed excited determinant keeps a small ground-state overlap
    report(f'{label}: not collapsed, small overlap with the ground state',
           not res['collapsed'] and res['overlap_ground'] < .05
           and res['margin'] > .05,
           f'<g|x> {res["overlap_ground"]:.1e}, <init|x> '
           f'{res["overlap_initial"]:.4f}, margin {res["margin"]:.3f}'
           + (f', <S^2> {res["s2"]:.4f}' if 's2' in res else ''))
    return res


# ORCA 6.1.1 DeltaSCF (UHF/def2-SVP NoRI VeryTightSCF, MORead ground state):
# E_ground, E_excited (Eh)
ORCA_DSCF = {
    'water/UHF': (-75.960983986734, -75.699811663044),
    # BetaConf 0,1,1,1,1,1 (HOMO-4 -> LUMO); <S^2> 0.807338, 29 cycles
    'CuCl2/UHF': (-2557.522738476118, -2557.378949261086),
}


def section1():
    print('1. against PySCF on the host')
    mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    mf = ground(scf.UHF(mol))
    out = {'water/UHF': check_cpu('water UHF HOMO->LUMO (a)', mf,
                                  [('a', 'HOMO', 'LUMO')], cscf.UHF(mol),
                                  1e-8)}
    mf = ground(dft.UKS(mol, xc='b3lyp'))
    check_cpu('water UKS-B3LYP HOMO->LUMO (a)', mf, [('a', 'HOMO', 'LUMO')],
              cdft.UKS(mol, xc='b3lyp'), 1e-7)
    # CuCl2 (178.7 deg, S=1/2): beta HOMO-4 (Cl sigma, non-degenerate) ->
    # LUMO (the Cu 3d hole).  The beta HOMO is one of a Cl pi pair split by
    # 4e-6 Eh; exciting one partner is ill-posed for MOM (the pair rotates
    # and the projection scores of the two tie), as is FeCl4- (Td: t1 -> e)
    mol = gto.M(atom=MOLS + 'tmc_cucl2.xyz', spin=1, basis='def2-svp',
                verbose=0)
    mf = ground(scf.UHF(mol))
    # the GPU orbital gradient of this state floors at 3-4e-7 (energy
    # constant to 1e-12), as for the CuCl2 ground state: |g| < 1e-6 here
    out['CuCl2/UHF'] = check_cpu(
        'CuCl2 UHF HOMO-4->LUMO (b), Cl sigma -> Cu 3d', mf,
        [('b', 'HOMO-4', 'LUMO')], cscf.UHF(mol), 1e-8, grad=1e-6)
    mol = gto.M(atom=H2CO, basis='def2-svp', verbose=0)
    mf = ground(scf.RHF(mol))
    check_cpu('formaldehyde RHF n^2 -> pi*^2', mf, [('HOMO', 'LUMO')],
              cscf.RHF(mol), 1e-8, rhf=True)
    mol = gto.M(atom=MOLS + 'alanine_dipeptide.xyz', basis='def2-svp',
                verbose=0)
    mf = ground(dft.UKS(mol, xc='b3lyp'), tight=False)
    check_cpu('alanine dipeptide UKS-B3LYP HOMO->LUMO (a)', mf,
              [('a', 'HOMO', 'LUMO')], cdft.UKS(mol, xc='b3lyp'), 1e-7)
    return out


def section2(out):
    print('2. against ORCA 6.1.1 DeltaSCF')
    for name, (e_g, e_x) in ORCA_DSCF.items():
        r = out[name]
        err = max(abs(r['e_ground'] - e_g), abs(r['e_tot'] - e_x))
        report(f'{name}: ground and ΔSCF energies vs ORCA', err < 2e-7,
               f'{r["e_tot"] - e_x:+.1e} (omega {r["omega_ev"]:.5f} vs '
               f'{(e_x - e_g) * D.HARTREE2EV:.5f} eV)')


def section3():
    print('3. MOM vs IMOM, collapse')
    mol = gto.M(atom=H2CO, basis='def2-svp', verbose=0)
    mf = ground(dft.UKS(mol, xc='b3lyp'))
    exc = [('a', 'HOMO', 'LUMO')]
    r_i = D.excite(mf, exc, method='imom', verbose=0)
    r_m = D.excite(mf, exc, method='mom', verbose=0)
    report('formaldehyde n -> pi*: MOM and IMOM reach the same state',
           abs(r_i['e_tot'] - r_m['e_tot']) < 1e-8,
           f'omega {r_i["omega_ev"]:.4f} / {r_m["omega_ev"]:.4f} eV')
    # the same guess without MOM: aufbau
    occ0 = D.excited_occupation(mf, exc)
    plain = mf.copy()
    plain.reset()
    from gpu4pyscf.lib.cupy_helper import tag_array
    dm0 = plain.make_rdm1(mf.mo_coeff, occ0)
    plain.kernel(dm0=tag_array(dm0, mo_coeff=mf.mo_coeff, mo_occ=occ0))
    report('without MOM the excited guess collapses to the ground state',
           abs(plain.e_tot - mf.e_tot) < 1e-7,
           f'E - E_ground {plain.e_tot - mf.e_tot:+.1e}')
    # an IMOM run whose reference is the ground state itself must be
    # reported as collapsed
    g2 = D.mom(mf.copy(), mf.mo_coeff, mf.mo_occ)
    g2.kernel(dm0=mf.make_rdm1())
    log = D.logger.new_logger(mf, 0)
    fake = D._result(g2, mf, mf.mo_coeff, mf.mo_occ, log.init_timer(), log)
    report('collapsed flag on a ground-state solution', fake['collapsed'],
           f'<g|x> {fake["overlap_ground"]:.4f}')


def section4():
    print('4. spin purification')
    mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    mf = ground(dft.RKS(mol, xc='b3lyp'))
    r = D.singlet(mf, 'HOMO', 'LUMO', verbose=0)
    m, t = r['mixed'], r['triplet']
    report('water B3LYP: <S^2> mixed ~ 1, triplet ~ 2',
           abs(m['s2'] - 1) < .05 and abs(t['s2'] - 2) < .05,
           f'{m["s2"]:.4f} {t["s2"]:.4f}')
    report('water B3LYP: E_S = 2 E_mixed - E_T, omega_T < omega_mix < omega_S',
           abs(r['e_singlet'] - (2 * m['e_tot'] - t['e_tot'])) < 1e-12
           and r['omega_triplet'] < m['omega'] < r['omega_singlet'],
           f'S {r["omega_singlet_ev"]:.4f} mixed {r["omega_mixed_ev"]:.4f} '
           f'T {r["omega_triplet_ev"]:.4f} eV')
    mt = mol.copy()
    mt.spin = 2
    mt.build(False, False)
    tg = ground(dft.UKS(mt, xc='b3lyp'))
    report('water B3LYP: ΔSCF triplet = aufbau triplet ground state',
           abs(t['e_tot'] - tg.e_tot) < 1e-8,
           f'{t["e_tot"] - tg.e_tot:+.1e}')


def section5():
    print('5. ΔSCF gradient')
    mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    mf = ground(scf.UHF(mol))
    res = D.excite(mf, [('a', 'HOMO', 'LUMO')], conv_tol=1e-12,
                   conv_tol_grad=1e-7, verbose=0)
    t = time.perf_counter()
    g = cp.asnumpy(res['mf'].nuc_grad_method().kernel())
    dt = time.perf_counter() - t
    xyz = mol.atom_coords()
    h = 1e-3
    err = 0.
    for ia, x in ((0, 2), (1, 1), (1, 2)):
        es = []
        for sgn in (1, -1):
            c = xyz.copy()
            c[ia, x] += sgn * h
            m2 = mol.set_geom_(c, unit='Bohr', inplace=False)
            mf2 = ground(scf.UHF(m2))
            r2 = D.track(res, mf2, conv_tol=1e-12, conv_tol_grad=1e-7,
                         verbose=0)
            assert r2['converged'] and r2['overlap_previous'] > .99
            es.append(r2['e_tot'])
        err = max(err, abs((es[0] - es[1]) / (2 * h) - g[ia, x]))
    report('water UHF ΔSCF: analytic gradient vs central difference',
           err < 2e-6, f'{err:.1e} Eh/bohr ({dt:.2f} s)')


def section6():
    print('6. tracking along the C=O stretch')
    from electrolites.active_space import cross_overlap
    prev = prev_g = None
    rows = []
    for d in (0., .04, .08, .12, .16):
        atom = H2CO.replace('O 0 0 0.6741', f'O 0 0 {0.6741 + d:.4f}')
        mol = gto.M(atom=atom, basis='def2-svp', verbose=0)
        mf = ground(dft.UKS(mol, xc='b3lyp'), tight=False)
        if prev is None:
            r = D.excite(mf, [('a', 'HOMO', 'LUMO')], verbose=0)
            r['overlap_previous'] = g_ov = 1.
        else:
            r = D.track(prev, mf, verbose=0)
            # the same overlap for the ground states: the reference scale
            # of how much any determinant changes over one step
            g_ov = D.determinant_overlap(
                prev_g.mo_coeff, prev_g.mo_occ, mf.mo_coeff, mf.mo_occ,
                cross_overlap(prev_g.mol, mol))
        rows.append((d, r['omega_ev'], r['overlap_previous'], r['collapsed'],
                     r['overlap_previous'] / g_ov))
        prev, prev_g = r, mf
    ov = min(x[2] for x in rows)
    ratio = min(x[4] for x in rows)
    om = np.array([x[1] for x in rows])
    d2 = abs(np.diff(om, 2)).max()
    report('formaldehyde n -> pi*: neighbour overlap, no collapse, smooth',
           ratio > .95 and not any(x[3] for x in rows) and d2 < .05,
           'omega ' + ' '.join(f'{x[1]:.3f}' for x in rows)
           + f' eV; min overlap {ov:.3f} ({ratio:.3f} of the ground-state '
           f'one); max |d2 omega| {d2:.3f}')


if __name__ == '__main__':
    out = section1()
    section2(out)
    section3()
    section4()
    section5()
    section6()
    print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
    sys.exit(1 if fails else 0)
