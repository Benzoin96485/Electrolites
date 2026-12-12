"""EFG, Fermi-contact/spin-dipolar hyperfine and broken-symmetry exchange
on the GPU (``electrolites.efg_hfc``, ``broken_symmetry``; roadmap M1
first-queue item 5):

1. EFG tensors at every nucleus against pyscf-properties ``prop.efg``
   (1e-9 a.u.): RHF water/def2-SVP, RHF glycine/def2-TZVP, UHF FeCl4-
   (S=5/2) and UHF CuCl2 (S=1/2)/def2-SVP; traceless and symmetric;
2. hyperfine tensors (FC + SD) against pyscf-properties
   ``prop.hfc.uhf.make_fcdip`` (1e-7 MHz): UHF OH, FeCl4-, CuCl2, UKS CuCl2;
   ``A_dip`` traceless; the spin density at the nucleus from the integral
   trace equals the one from the AO values;
3. against ORCA 6.1.1 (``%eprnmr ... aiso, adip, fgrad``; same HF
   determinants): EFG principal values and eta, A_iso and the A_dip
   principal values (printed decimals);
4. broken symmetry against ORCA 6.1.1 (``%scf BrokenSym 1,1``, UHF/def2-SVP,
   VeryTightSCF): linear H-He-H (1.625 A) and planar [Cu2Cl6]2-
   (idealised D2h): E_HS, E_BS, <S^2> of both and J1, J2, J3;
5. timing: all-atom EFG and HFC of the Cu macrocycle (60 atoms, UKS
   S=3/2) on the GPU against pyscf-properties on the host.

    python tests/test_efg_hfc.py
"""
import os
import sys
import time
import warnings

import numpy as np
import cupy as cp

import electrolites
electrolites.enable('efg_hfc', 'broken_symmetry')

from pyscf import gto                                           # noqa: E402
from pyscf.data import nist                                     # noqa: E402
from gpu4pyscf import scf, dft                                  # noqa: E402
from electrolites import efg_hfc, broken_symmetry as bsmod      # noqa: E402

warnings.filterwarnings('ignore', message='Module .* is under testing')
from pyscf.prop.efg import rhf as cpu_efg                       # noqa: E402
from pyscf.prop.hfc import uhf as cpu_hfc                       # noqa: E402

MOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                    'benchmarks', 'molecules', '')
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:60s} {detail}', flush=True)


def converge(mf, tight=True):
    mf.conv_tol = 1e-12 if tight else 1e-10
    if tight:
        mf.conv_tol_grad = 3e-7
        mf.direct_scf = False   # incremental J/K rounding floors |g|
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        mf.level_shift = .25
        mf.kernel(dm0=mf.make_rdm1())
        mf.level_shift = 0
        mf.kernel(dm0=mf.make_rdm1())
    assert mf.converged
    return mf


def systems():
    out = {}
    m = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    out['water/RHF'] = converge(scf.RHF(m))
    m = gto.M(atom=MOLS + 'glycine.xyz', basis='def2-tzvp', verbose=0)
    out['glycine/RHF'] = converge(scf.RHF(m))
    m = gto.M(atom='O 0 0 0; H 0 0 0.97', spin=1, basis='def2-svp',
              verbose=0)
    out['OH/UHF'] = converge(scf.UHF(m))
    m = gto.M(atom=MOLS + 'tmc_fecl4.xyz', charge=-1, spin=5,
              basis='def2-svp', verbose=0)
    out['FeCl4-/UHF'] = converge(scf.UHF(m))
    m = gto.M(atom=MOLS + 'tmc_cucl2.xyz', spin=1, basis='def2-svp',
              verbose=0)
    out['CuCl2/UHF'] = converge(scf.UHF(m))
    out['CuCl2/UKS'] = converge(dft.UKS(m, xc='b3lyp'), tight=False)
    return out


def check_efg(name, mf):
    t = time.perf_counter()
    g = efg_hfc.efg(mf, verbose=0)
    tg = time.perf_counter() - t
    t = time.perf_counter()
    ref = cpu_efg.kernel(mf.to_cpu())
    tc = time.perf_counter() - t
    err = max(abs(r['V'] - ref[i]).max() for i, r in enumerate(g))
    tr = max(abs(np.trace(r['V'])) + abs(r['V'] - r['V'].T).max() for r in g)
    report(f'{name}: EFG vs pyscf-properties, traceless',
           err < 1e-9 and tr < 1e-9,
           f'{err:.1e} {tr:.1e} (GPU {tg:.2f} s, host {tc:.2f} s)')
    return g


def check_hfc(name, mf):
    from gpu4pyscf.dft import numint
    mol = mf.mol
    t = time.perf_counter()
    h = efg_hfc.hfc(mf, verbose=0)
    tg = time.perf_counter() - t
    cpu = mf.to_cpu()
    obj = cpu_hfc.HyperfineCoupling(cpu)
    obj.verbose = 0
    t = time.perf_counter()
    ref = cpu_hfc.make_fcdip(obj, cpu.make_rdm1(), range(mol.natm), verbose=0)
    tc = time.perf_counter() - t
    err = max(abs(r['A'] - ref[i]).max() for i, r in enumerate(h))
    scale = max(abs(r).max() for r in ref)
    dm = mf.make_rdm1()
    ao = numint.eval_ao(mol, cp.asarray(mol.atom_coords()), deriv=0)
    rho = cp.asnumpy(cp.einsum('gp,pq,gq->g', ao, dm[0] - dm[1], ao))
    erho = max(abs(r['rho_spin'] - rho[r['atom']]) for r in h)
    etr = max(abs(np.trace(r['A_dip'])) for r in h)
    report(f'{name}: HFC (FC+SD) vs pyscf-properties',
           err < 1e-9 * max(scale, 1) and erho < 1e-8 and etr < 1e-9,
           f'{err:.1e} MHz (max |A| {scale:.1f}), rho_s {erho:.1e}, '
           f'tr A_dip {etr:.1e} (GPU {tg:.2f} s, host {tc:.2f} s)')
    return h


# ORCA 6.1.1 (%eprnmr fgrad; RHF/UHF def2-SVP, glycine def2-TZVP, NoRI,
# VeryTightSCF): V principal values (|Vxx| <= |Vyy| <= |Vzz|, a.u.), eta,
# e^2qQ/h (MHz; 17O, 14N, 2H, 35Cl, 63Cu, 57Fe* Q = 0.16 b) and for 57Fe
# the Moessbauer Delta E_Q (mm/s)
ORCA_EFG = {
    'water/RHF': {
        0: (0.2008365, 1.767537, -1.9683735, 0.795937, 11.830721, None),  # O
        1: (-0.2161137, -0.2833413, 0.499455, 0.134602, 0.335379, None),  # H
        2: (-0.2161137, -0.2833413, 0.499455, 0.134602, 0.335379, None),  # H
    },
    'glycine/RHF': {
        0: (0.4270657, 0.6855266, -1.1125922, 0.232305, -5.34343, None),  # N
        3: (0.760915, 0.9570569, -1.7179719, 0.114171, 10.325706, None),  # O
        4: (-0.2909992, -1.3011341, 1.5921333, 0.634454, -9.569366, None),  # O
    },
    'FeCl4-/UHF': {
        0: (-0.0430195, -0.0849224, 0.1279419, 0.327516, 4.809899, 0.210997),  # Fe
        1: (-0.454537, -0.5078429, 0.9623799, 0.05539, -18.463155, None),  # Cl
        2: (-0.471434, -0.524272, 0.995706, 0.053066, -19.102512, None),  # Cl
        3: (-0.4545414, -0.5078386, 0.9623799, 0.055381, -18.463155, None),  # Cl
        4: (-0.4713549, -0.5241959, 0.9955509, 0.053077, -19.099536, None),  # Cl
    },
    'CuCl2/UHF': {
        0: (-1.0365304, -1.0365444, 2.0730748, 7e-06, -107.162006, None),  # Cu
        1: (-0.7382938, -0.7383081, 1.4766019, 1e-05, -28.328448, None),  # Cl
        2: (-0.7353957, -0.735409, 1.4708047, 9e-06, -28.21723, None),  # Cl
    },
}
# ORCA 6.1.1 (aiso, adip): A_iso (FC) and the A(SD) principal values (MHz;
# 57Fe, 35Cl, 63Cu)
ORCA_HFC = {
    'FeCl4-/UHF': {
        0: (6.8464, (-0.0132, -0.0079, 0.0211)),  # Fe
        1: (7.3889, (-1.1413, -1.0515, 2.1928)),  # Cl
        2: (7.2867, (-1.2154, -1.1138, 2.3292)),  # Cl
        3: (7.3889, (-1.1413, -1.0515, 2.1928)),  # Cl
        4: (7.2874, (-1.2152, -1.1135, 2.3287)),  # Cl
    },
    'CuCl2/UHF': {
        0: (715.605, (-326.8688, -326.8157, 653.6845)),  # Cu
        1: (2.8182, (-1.1746, 0.5787, 0.5959)),  # Cl
        2: (2.8198, (-1.1494, 0.5659, 0.5835)),  # Cl
    },
}
# %scf BrokenSym 1,1: E_HS, E_BS (Eh), <S^2>_HS, <S^2>_BS, J1, J2, J3 (cm-1)
ORCA_BS = {
    'HHeH': ('H 0 0 -1.625; He 0 0 0; H 0 0 1.625', 0, 2, [2],
             (-3.82582239912569, -3.82679384257184, 2.000375, 0.994594,
              -213.19, -106.59, -211.96)),
    '[Cu2Cl6]2-': ('Cu 1.695738 0 0; Cu -1.695738 0 0; Cl 0 1.553857 0; '
                   'Cl 0 -1.553857 0; Cl 3.215816 1.658874 0; '
                   'Cl 3.215816 -1.658874 0; Cl -3.215816 1.658874 0; '
                   'Cl -3.215816 -1.658874 0', -2, 2, [1, 6, 7],
                   (-6033.92310144338262, -6033.92295194397229, 2.008666,
                    1.007968, 32.81, 16.40, 32.79)),
}


def check_bs(label, atom, charge, spin, flip, ref):
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis='def2-svp',
                verbose=0)
    mf = scf.UHF(mol)
    mf.conv_tol_grad = 3e-7
    mf.direct_scf = False
    t = time.perf_counter()
    res = bsmod.broken_symmetry(mf, flip, conv_tol=1e-12, verbose=0)
    dt = time.perf_counter() - t
    e_hs, e_bs, s2hs, s2bs, j1, j2, j3 = ref
    report(f'{label}: E_HS, E_BS vs ORCA',
           abs(res['e_hs'] - e_hs) < 1e-7 and abs(res['e_bs'] - e_bs) < 1e-7,
           f'{res["e_hs"] - e_hs:+.1e} {res["e_bs"] - e_bs:+.1e} ({dt:.1f} s)')
    report(f'{label}: <S^2> HS / BS vs ORCA',
           abs(res['s2_hs'] - s2hs) < 2e-5 and abs(res['s2_bs'] - s2bs) < 2e-5,
           f'{res["s2_hs"]:.6f} / {res["s2_bs"]:.6f}')
    jj = res['J']
    # the same formulas on ORCA's final energies and <S^2>
    jr = bsmod.exchange_couplings(e_hs, e_bs, s2hs, s2bs, res['s_max'])
    err = max(abs(jj[k] - jr[k]) for k in ('J1', 'J2', 'J3'))
    report(f'{label}: J1, J2, J3 vs ORCA energies and <S^2>', err < 2e-3,
           f'{jj["J1"]:.3f} {jj["J2"]:.3f} {jj["J3"]:.3f} cm-1 (max err '
           f'{err:.1e}); magnetic UCO overlap {res["sigma_magnetic"]:.4f}')
    # ORCA's printed J: for HHeH its printed gap (213.187 cm-1) is 0.02
    # cm-1 below its own final energies (213.205 cm-1)
    err = max(abs(jj['J1'] - j1), abs(jj['J2'] - j2), abs(jj['J3'] - j3))
    report(f'{label}: J1, J2, J3 vs ORCA printed', err < 0.05,
           f'{j1} {j2} {j3} cm-1 (max err {err:.3f})')


if __name__ == '__main__':
    mfs = systems()
    print('1. EFG vs pyscf-properties')
    efgs = {n: check_efg(n, mf) for n, mf in mfs.items()}
    print('2. HFC vs pyscf-properties')
    hfcs = {n: check_hfc(n, mf) for n, mf in mfs.items() if mf.mol.spin}
    print('3. vs ORCA 6.1.1')
    # ORCA's quadrupole moments (barn; Pyykkö 2018, recovered as
    # e^2qQ / (V_zz * 234.9647) from its output)
    q_orca = {'H': 0.0028578, 'N': 0.02044, 'O': -0.02558, 'Cl': -0.08165,
              'Cu': -0.220}
    mhz_per_mms = (efg_hfc.FE57_EGAMMA_KEV * 1e3 * nist.E_CHARGE
                   / nist.PLANCK / (nist.LIGHT_SPEED_SI * 1e3) / 1e6)
    for name, ref in ORCA_EFG.items():
        mf = mfs[name]
        g_orca = efg_hfc.efg(mf, quad_moments=q_orca, verbose=0)
        for k, (vxx, vyy, vzz, eta, cq, deq) in ref.items():
            r = efgs[name][k]
            tol = 2e-5 * max(1, abs(vzz))
            err = max(abs(np.asarray(r['principal']) - (vxx, vyy, vzz)).max(),
                      abs(r['eta'] - eta) * abs(vzz))
            msg = f'V, eta*Vzz {err:.1e}'
            if (name, k) == ('CuCl2/UHF', 0):
                # near-linear CuCl2 (178.7 deg): the in-plane splitting
                # V_xx - V_yy (eta ~ 1e-5) rides on a soft orbital rotation;
                # it is 2e-7 a.u. at |g| < 3e-7 and 1.3e-5 (ORCA 1.4e-5) at
                # |g| ~ 3e-8 at the same energy (2e-12 Eh).  Compare V_zz and the
                # in-plane mean; report the splitting
                pr = np.asarray(r['principal'])
                err = max(abs(pr[2] - vzz), abs(pr[:2].mean() - (vxx + vyy) / 2))
                msg = (f'V_zz, (V_xx+V_yy)/2 {err:.1e}; V_xx-V_yy '
                       f'{pr[0] - pr[1]:.1e} (ORCA {vxx - vyy:.1e})')
            ok = err < tol
            if r['C_Q_MHz'] is not None:
                c2 = g_orca[k]['C_Q_MHz']
                ok = ok and np.sign(r['C_Q_MHz']) == np.sign(cq) \
                    and abs(c2 - cq) < 5e-5 * abs(cq) + 2e-6
                msg += (f'; C_Q {r["C_Q_MHz"]:.4f} (Q {r["Q"]}), with ORCA Q '
                        f'{c2:.6f} vs {cq} MHz')
            if deq is not None:
                # ORCA: 11.6 MHz per mm/s; here E_gamma / (h c)
                d2 = r['mossbauer_dEQ_mm_s'] * mhz_per_mms / 11.6
                ok = ok and abs(d2 - deq) < 2e-5 and abs(
                    r['mossbauer_e2qQ_MHz'] - cq) < 5e-5 * abs(cq)
                msg += (f'; Delta E_Q {r["mossbauer_dEQ_mm_s"]:.6f} mm/s '
                        f'({d2:.6f} at 11.6 MHz/(mm/s) vs {deq})')
            report(f'{name} {r["symbol"]}{k}: EFG vs ORCA', ok, msg)
    for name, ref in ORCA_HFC.items():
        for k, (aiso, adip) in ref.items():
            r = hfcs[name][k]
            err = max(abs(r['A_iso'] - aiso),
                      abs(np.sort(r['principal_dip']) - np.sort(adip)).max())
            tol = 2e-3 + 2e-5 * abs(aiso)
            report(f'{name} {r["symbol"]}{k}: A_iso, A_dip vs ORCA', err < tol,
                   f'A_iso {r["A_iso"]:.4f} vs {aiso}; max err {err:.1e} MHz')
    print('4. broken symmetry vs ORCA 6.1.1')
    for label, (atom, charge, spin, flip, ref) in ORCA_BS.items():
        check_bs(label, atom, charge, spin, flip, ref)
    print('5. larger case: Cu macrocycle (60 atoms) UKS, all atoms')
    mol = gto.M(atom=MOLS + 'tmc_cu_macrocycle.xyz', charge=2, spin=3,
                basis='def2-svp', verbose=0)
    mf = converge(dft.UKS(mol, xc='b3lyp').density_fit(), tight=False)
    check_efg('Cu macrocycle/UKS', mf)
    check_hfc('Cu macrocycle/UKS', mf)
    print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
    sys.exit(1 if fails else 0)
