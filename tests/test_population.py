"""Population analysis, NTOs and FOD on the GPU (``electrolites.population``,
``nto_gpu``, ``fod``; roadmap M1 first-queue item 2):

1. Mulliken, meta-Löwdin and spin populations through ``mf.mulliken_pop`` /
   ``mulliken_meta`` / ``pop`` / ``mulliken_spin_pop`` /
   ``mulliken_meta_spin`` against PySCF's host functions on the same
   density (1e-10): RKS water/def2-SVP, RKS glycine/def2-TZVP, ROHF OH,
   UHF FeCl4- sextet and UKS CuCl2 doublet;
2. sum rules on every case: charges add to the molecular charge and spins to
   ``N_alpha - N_beta`` (Mulliken, Löwdin, meta-Löwdin); Mayer
   ``sum_B B_AB = 2 N_A``; closed-shell free valence zero; symmetric bond
   orders;
3. Löwdin populations, Löwdin and Mayer bond orders against a host
   implementation written from ORCA's equations (scipy ``sqrtm``);
4. against ORCA 6.1.1 (HF, NoRI NoCOSX VeryTightSCF; numbers copied from the
   outputs and verified against unrounded ORCA 7 values for FeCl4- and
   CuCl2): Mulliken, Löwdin charges and spins, Mayer NA/QA/VA/BVA/FA and
   bond orders, Löwdin bond orders, for RHF water/def2-SVP, RHF
   glycine/def2-TZVP, UHF FeCl4- (S=5/2) and UHF CuCl2 (S=1/2)/def2-SVP;
5. NTOs: weights against PySCF's ``get_nto`` (RKS TDA/TDDFT; UKS TDA; UKS
   TDDFT after undoing PySCF's normalisation), the leading NTO pair, the
   amplitude rebuilt from NTOs, and transition dipoles from
   ``transition_dm`` against ``td.transition_dipole()``;
6. FOD against ORCA 6.1.1 ``! FOD`` (TPSS/def2-TZVP, T_el = 5000 K):
   N_FOD and the per-atom FOD of p-benzyne, water and FeCl4-.

    python tests/test_population.py
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import cupy as cp
import scipy.linalg

import electrolites
electrolites.enable('population', 'nto', 'fod')

from pyscf import gto                                          # noqa: E402
from pyscf.scf import hf as cpu_hf, uhf as cpu_uhf             # noqa: E402
from gpu4pyscf import scf, dft                                 # noqa: E402
from electrolites import population, nto_gpu, fod               # noqa: E402

MOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                    'benchmarks', 'molecules', '')
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:58s} {detail}', flush=True)


def maxdiff(a, b):
    return float(np.max(abs(np.asarray(a) - np.asarray(b))))


# --------------------------------------------------------------- systems
def system(name):
    if name == 'water':
        mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
        return mol, dft.RKS(mol, xc='b3lyp')
    if name == 'water/HF':
        mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
        return mol, scf.RHF(mol)
    if name == 'glycine':
        mol = gto.M(atom=MOLS + 'glycine.xyz', basis='def2-tzvp', verbose=0)
        return mol, dft.RKS(mol, xc='pbe0')
    if name == 'glycine/HF':
        mol = gto.M(atom=MOLS + 'glycine.xyz', basis='def2-tzvp', verbose=0)
        return mol, scf.RHF(mol)
    if name == 'OH/ROHF':
        mol = gto.M(atom='O 0 0 0; H 0 0 0.97', spin=1, basis='def2-svp',
                    verbose=0)
        return mol, scf.ROHF(mol)
    if name == 'FeCl4-/UHF':
        mol = gto.M(atom=MOLS + 'tmc_fecl4.xyz', charge=-1, spin=5,
                    basis='def2-svp', verbose=0)
        return mol, scf.UHF(mol)
    if name == 'CuCl2/UHF':
        mol = gto.M(atom=MOLS + 'tmc_cucl2.xyz', spin=1, basis='def2-svp',
                    verbose=0)
        return mol, scf.UHF(mol)
    if name == 'CuCl2/UKS':
        mol = gto.M(atom=MOLS + 'tmc_cucl2.xyz', spin=1, basis='def2-svp',
                    verbose=0)
        return mol, dft.UKS(mol, xc='b3lyp')
    if name == 'FeCl4-/UKS':
        mol = gto.M(atom=MOLS + 'tmc_fecl4.xyz', charge=-1, spin=5,
                    basis='def2-svp', verbose=0)
        return mol, dft.UKS(mol, xc='b3lyp')
    raise KeyError(name)


_cache = {}


def run(name):
    if name not in _cache:
        mol, mf = system(name)
        if getattr(mf, 'xc', None) is None:      # the ORCA comparisons
            mf.conv_tol = 1e-12
            mf.conv_tol_grad = 3e-7   # the default sqrt(conv_tol) leaves
            mf.max_cycle = 200        # ~1e-5 in spin populations
            mf.direct_scf = False     # no incremental J/K: its rounding
                                      # floors |g| near the target
        else:
            mf.conv_tol = 1e-10
        mf.kernel()
        if not mf.converged:
            # DIIS can stall on the open-shell TM cases at the tight
            # gradient target: settle with a level shift, then finish
            # unshifted from that density
            mf.level_shift = .25
            mf.kernel(dm0=mf.make_rdm1())
            mf.level_shift = 0
            mf.kernel(dm0=mf.make_rdm1())
        assert mf.converged, name
        _cache[name] = (mol, mf)
    return _cache[name]


# ----------------------------------------------------- host references
def host_lowdin(mol, dm, s):
    da, db = (dm * .5, dm * .5) if dm.ndim == 2 else (dm[0], dm[1])
    sh = scipy.linalg.sqrtm(s).real
    ao = np.zeros(mol.nao, dtype=int)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        ao[p0:p1] = ia
    pa = np.diag(sh @ da @ sh)
    pb = np.diag(sh @ db @ sh)
    na = np.bincount(ao, pa, mol.natm)
    nb = np.bincount(ao, pb, mol.natm)
    pl = sh @ (da + db) @ sh
    ps, rs = (da + db) @ s, (da - db) @ s
    lb = np.zeros((mol.natm, mol.natm))
    mb = np.zeros((mol.natm, mol.natm))
    sl = [slice(p0, p1) for _, _, p0, p1 in mol.aoslice_by_atom()]
    for a in range(mol.natm):
        for b in range(mol.natm):
            lb[a, b] = (pl[sl[a], sl[b]]**2).sum()
            mb[a, b] = ((ps[sl[a], sl[b]] * ps[sl[b], sl[a]].T).sum()
                        + (rs[sl[a], sl[b]] * rs[sl[b], sl[a]].T).sum())
    return mol.atom_charges() - na - nb, na - nb, lb, mb


# ------------------------------------------------------ 1-3: PySCF, sums
def check_pyscf(name):
    mol, mf = run(name)
    dm = mf.make_rdm1()
    dmh = dm.get()
    s = mol.intor_symmetric('int1e_ovlp')
    unrestricted = dm.ndim == 3 and not mf.istype('ROHF')
    t = time.perf_counter()
    if unrestricted:
        (pa, pb), chg = mf.mulliken_pop(verbose=0)
        (ra, rb), rchg = cpu_uhf.mulliken_pop(mol, dmh, s, verbose=0)
        d1 = max(maxdiff(pa, ra), maxdiff(pb, rb), maxdiff(chg, rchg))
        (pa, pb), chg = mf.mulliken_meta(verbose=0)
        (ra, rb), rchg = cpu_uhf.mulliken_meta(mol, dmh, verbose=0, s=s)
        d2 = max(maxdiff(pa, ra), maxdiff(pb, rb), maxdiff(chg, rchg))
        sp, ms = mf.mulliken_spin_pop(verbose=0)
        rsp, rms = cpu_uhf.mulliken_spin_pop(mol, dmh, s, verbose=0)
        sp2, ms2 = mf.mulliken_meta_spin(verbose=0)
        rsp2, rms2 = cpu_uhf.mulliken_meta_spin(mol, dmh, verbose=0, s=s)
        d3 = max(maxdiff(sp, rsp), maxdiff(ms, rms), maxdiff(sp2, rsp2),
                 maxdiff(ms2, rms2))
        (pa2, pb2), _ = mf.pop(verbose=0)
        d2 = max(d2, maxdiff(pa2, pa))
    else:
        pop, chg = mf.mulliken_pop(verbose=0)
        rpop, rchg = cpu_hf.mulliken_pop(mol, dmh, s, verbose=0)
        d1 = max(maxdiff(pop, rpop), maxdiff(chg, rchg))
        pop, chg = mf.mulliken_meta(verbose=0)
        rpop, rchg = cpu_hf.mulliken_meta(mol, dmh, verbose=0, s=s)
        d2 = max(maxdiff(pop, rpop), maxdiff(chg, rchg))
        d2 = max(d2, maxdiff(mf.pop(verbose=0)[1], rchg))
        d3 = 0.
    tg = time.perf_counter() - t
    report(f'{name}: Mulliken / meta-Löwdin / spin vs PySCF',
           max(d1, d2, d3) < 1e-10,
           f'{d1:.1e} {d2:.1e} {d3:.1e}  ({tg:.2f} s)')

    out = population.analyze(mf, verbose=0)
    nalpha, nbeta = mol.nelec
    for m in ('mulliken', 'lowdin', 'meta_lowdin'):
        q, sp = out[m]['charges'], out[m]['spin']
        err = max(abs(q.sum() - mol.charge), abs(sp.sum() - (nalpha - nbeta)))
        report(f'{name}: {m} charge and spin sums', err < 1e-9, f'{err:.1e}')
    may = out['mayer']
    err = maxdiff(may['bond_order'].sum(axis=1), 2 * may['NA'])
    if not unrestricted and not mf.istype('ROHF'):
        err = max(err, float(abs(may['FA']).max()))
    err = max(err, maxdiff(may['bond_order'], may['bond_order'].T),
              maxdiff(out['lowdin']['bond_order'],
                      out['lowdin']['bond_order'].T))
    report(f'{name}: Mayer sum_B B_AB = 2 N_A, symmetry'
           + ('' if unrestricted else ', FA = 0'), err < 1e-9, f'{err:.1e}')

    q, sp, lb, mb = host_lowdin(mol, dmh, s)
    err = max(maxdiff(out['lowdin']['charges'], q),
              maxdiff(out['lowdin']['spin'], sp),
              maxdiff(out['lowdin']['bond_order'], lb),
              maxdiff(may['bond_order'], mb))
    report(f'{name}: Löwdin pops/bonds, Mayer bonds vs host', err < 1e-10,
           f'{err:.1e}')
    return out


# ----------------------------------------------------------- 4: ORCA
# ORCA 6.1.1 outputs (HF, NoRI NoCOSX VeryTightSCF, Mayer Loewdin bond
# orders at threshold 0); atoms in input order, bonds as {(A, B): value}.
# Charges and spins are printed with 6 decimals, Mayer valences and both
# bond orders with 4.
ORCA_POP = {
    'water/HF': dict(
        energy=-75.960983986734,
        mulliken_charge=[-0.34749, 0.173745, 0.173745],
        lowdin_charge=[-0.156045, 0.078023, 0.078023],
        mayer_VA=[1.9944, 1.0038, 1.0038],
        mayer_BVA=[1.9944, 1.0038, 1.0038],
        mayer_FA=[-0.0, -0.0, -0.0],
        lowdin_bonds={(0, 1): 1.1524, (0, 2): 1.1524, (1, 2): 0.0554},
        mayer_bonds={(0, 1): 0.9972, (0, 2): 0.9972, (1, 2): 0.0066},
    ),
    'glycine/HF': dict(
        energy=-282.950608022625,
        mulliken_charge=[-0.527099, -0.039158, 0.462416, -0.491106, -0.488402, 0.226774, 0.226773, 0.130726, 0.130726, 0.368349],
        lowdin_charge=[-0.17518, -0.260962, -0.419082, 0.005193, 0.046599, 0.153882, 0.153881, 0.139727, 0.139727, 0.216215],
        mayer_VA=[2.8976, 3.8787, 4.1538, 1.9725, 1.9483, 0.9517, 0.9517, 0.9754, 0.9754, 0.8891],
        mayer_BVA=[2.8976, 3.8787, 4.1538, 1.9725, 1.9483, 0.9517, 0.9517, 0.9754, 0.9754, 0.8891],
        mayer_FA=[0.0, 0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0, 0.0, 0.0],
        lowdin_bonds={(0, 1): 1.4277, (0, 2): 0.1325, (0, 3): 0.0203, (0, 4): 0.0076, (0, 5): 0.9549, (0, 6): 0.9549, (0, 7): 0.0508, (0, 8): 0.0508, (0, 9): 0.0019, (1, 2): 1.1642, (1, 3): 0.1394, (1, 4): 0.1181, (1, 5): 0.0883, (1, 6): 0.0883, (1, 7): 0.8628, (1, 8): 0.8628, (1, 9): 0.0136, (2, 3): 2.6336, (2, 4): 1.7527, (2, 5): 0.0099, (2, 6): 0.0099, (2, 7): 0.0857, (2, 8): 0.0857, (2, 9): 0.1172, (3, 4): 0.1485, (3, 5): 0.0064, (3, 6): 0.0064, (3, 7): 0.0074, (3, 8): 0.0074, (3, 9): 0.0269, (4, 5): 0.0006, (4, 6): 0.0006, (4, 7): 0.0057, (4, 8): 0.0057, (4, 9): 0.9529, (5, 6): 0.0371, (5, 7): 0.0069, (5, 8): 0.0033, (5, 9): 0.0001, (6, 7): 0.0033, (6, 8): 0.0069, (6, 9): 0.0001, (7, 8): 0.0275, (7, 9): 0.0005, (8, 9): 0.0005},
        mayer_bonds={(0, 1): 1.0149, (0, 2): 0.0196, (0, 3): 0.0001, (0, 4): -0.0014, (0, 5): 0.9397, (0, 6): 0.9397, (0, 7): -0.0085, (0, 8): -0.0085, (0, 9): 0.0019, (1, 2): 0.9966, (1, 3): -0.0311, (1, 4): -0.0452, (1, 5): 0.0004, (1, 6): 0.0004, (1, 7): 0.9657, (1, 8): 0.9657, (1, 9): 0.0113, (2, 3): 1.9622, (2, 4): 1.1489, (2, 5): 0.0026, (2, 6): 0.0026, (2, 7): 0.0034, (2, 8): 0.0034, (2, 9): 0.0147, (3, 4): -0.0051, (3, 5): 0.0071, (3, 6): 0.0071, (3, 7): 0.0074, (3, 8): 0.0074, (3, 9): 0.0175, (4, 5): 0.0, (4, 6): 0.0, (4, 7): 0.0039, (4, 8): 0.0039, (4, 9): 0.8432, (5, 6): -0.002, (5, 7): 0.0062, (5, 8): -0.0023, (5, 9): -0.0, (6, 7): -0.0023, (6, 8): 0.0062, (6, 9): -0.0, (7, 8): -0.0006, (7, 9): 0.0003, (8, 9): 0.0003},
    ),
    'FeCl4-/UHF': dict(
        energy=-3099.992606022096,
        mulliken_charge=[1.108998, -0.524108, -0.530407, -0.524107, -0.530376],
        mulliken_spin=[4.630294, 0.093781, 0.091064, 0.09378, 0.09108],
        lowdin_charge=[0.536416, -0.378859, -0.389374, -0.378859, -0.389324],
        lowdin_spin=[4.595944, 0.102465, 0.099555, 0.102464, 0.099572],
        mayer_VA=[7.5411, 0.8194, 0.8084, 0.8194, 0.8084],
        mayer_BVA=[3.1752, 0.8146, 0.8038, 0.8146, 0.8039],
        mayer_FA=[4.3659, 0.0048, 0.0046, 0.0048, 0.0046],
        lowdin_bonds={(0, 1): 0.926, (0, 2): 0.9102, (0, 3): 0.926, (0, 4): 0.9103, (1, 2): 0.0125, (1, 3): 0.0147, (1, 4): 0.0153, (2, 3): 0.0153, (2, 4): 0.0148, (3, 4): 0.0125},
        mayer_bonds={(0, 1): 0.7992, (0, 2): 0.7884, (0, 3): 0.7992, (0, 4): 0.7884, (1, 2): 0.0051, (1, 3): 0.0052, (1, 4): 0.0052, (2, 3): 0.0052, (2, 4): 0.0052, (3, 4): 0.0051},
    ),
    'CuCl2/UHF': dict(
        energy=-2557.522738476115,
        mulliken_charge=[0.85747, -0.429062, -0.428408],
        mulliken_spin=[1.025837, -0.01298, -0.012857],
        lowdin_charge=[0.596166, -0.298682, -0.297483],
        lowdin_spin=[1.01006, -0.005097, -0.004963],
        mayer_VA=[2.7817, 0.9366, 0.9379],
        mayer_BVA=[1.8398, 0.9365, 0.9377],
        mayer_FA=[0.9419, 0.0002, 0.0002],
        lowdin_bonds={(0, 1): 1.0964, (0, 2): 1.0985, (1, 2): 0.015},
        mayer_bonds={(0, 1): 0.9193, (0, 2): 0.9205, (1, 2): 0.0172},
    ),
}

# ORCA 6.1.1 ``! FOD`` (TPSS/def2-TZVP, RI-J def2/J, DefGrid2, 5000 K;
# UKS with one Fermi level per spin): N_FOD and the per-atom sums of
# "FOD BASED MULLIKEN REDUCED ORBITAL CHARGES"
ORCA_FOD = {
    'p-benzyne': ('pbenzyne.xyz', 0, 0, dict(
        n_fod=1.115236,
        atom_fod=[0.413808, 0.059665, 0.059665, 0.413807, 0.059665, 0.059664,
                  0.012241, 0.012241, 0.012241, 0.012241])),
    'water': (WATER, 0, 0, dict(
        n_fod=0.000825, atom_fod=[0.000277, 0.000273, 0.000273])),
    'FeCl4- (S=5/2)': ('tmc_fecl4.xyz', -1, 5, dict(
        n_fod=0.317719, n_fod_spin=(0.001693, 0.316025),
        atom_fod=[0.129128, 0.045334, 0.048966, 0.045331, 0.048957])),
}


def check_orca(name, ref):
    mol, mf = run(name)
    report(f'{name}: SCF energy vs ORCA', abs(mf.e_tot - ref['energy']) < 2e-8,
           f'{mf.e_tot - ref["energy"]:+.1e}')
    out = population.analyze(mf, verbose=0)
    if 'mulliken_spin' in ref:
        # VeryTightSCF reproduces every printed 6.1.1 entry. A second
        # rounding of the Fe charge crosses the old 2e-6 threshold.
        path = Path(__file__).resolve().parents[1]/'benchmarks/data/population_stationary_orca7.json'
        records = json.loads(path.read_text())
        tag = {'FeCl4-/UHF': 'fecl4', 'CuCl2/UHF': 'cucl2'}[name]
        very, extreme = (records[tag+'-'+suffix] for suffix in ('v', 'x'))
        ref = ref.copy()
        for method in ('mulliken', 'lowdin'):
            for field, entry in [('charge', 'charges'), ('spin', 'spin')]:
                key = method+'_'+field
                np.testing.assert_array_equal(np.round(very[key], 6), ref[key])
                ref[key] = very[key]
                err = maxdiff(out[method][entry], extreme[key])
                report(f'{name}: {key} vs ORCA 7 ExtremeSCF', err < 1e-6, f'{err:.1e}')
    pairs = [('Mulliken charges', out['mulliken']['charges'],
              ref['mulliken_charge']),
             ('Löwdin charges', out['lowdin']['charges'],
              ref['lowdin_charge']),
             ('Mayer VA', out['mayer']['VA'], ref['mayer_VA']),
             ('Mayer BVA', out['mayer']['BVA'], ref['mayer_BVA']),
             ('Mayer FA', out['mayer']['FA'], ref['mayer_FA'])]
    if 'mulliken_spin' in ref:
        pairs += [('Mulliken spins', out['mulliken']['spin'],
                   ref['mulliken_spin']),
                  ('Löwdin spins', out['lowdin']['spin'], ref['lowdin_spin'])]
    for label, val, r in pairs:
        err = maxdiff(val, r)
        # Keep the original VeryTightSCF tolerances. Fe spin changes by
        # about 5e-6 when the native orbital gradient is tightened.
        tol = 6e-5 if 'Mayer' in label else 1e-5 if 'spin' in label else 2e-6
        report(f'{name}: {label} vs ORCA', err < tol, f'{err:.1e}')
    for key, mat in (('mayer_bonds', out['mayer']['bond_order']),
                     ('lowdin_bonds', out['lowdin']['bond_order'])):
        err = max(abs(mat[a, b] - v) for (a, b), v in ref[key].items())
        report(f'{name}: {key} vs ORCA ({len(ref[key])} pairs)', err < 6e-5,
               f'{err:.1e}')


# ------------------------------------------------------------- 5: NTOs
def check_nto(name, kind, states=(1, 3)):
    mol, mf = run(name)
    td = getattr(mf, kind)().set(nstates=4, conv_tol=1e-9)
    td.kernel()
    s = mf.get_ovlp()
    r = cp.asarray(mol.intor('int1e_r'))
    restricted = mf.mo_coeff.ndim == 2
    for st in states:
        w, c = nto_gpu.get_nto(td, st, verbose=0)
        wr, cr = td.get_nto(st, verbose=0)
        if restricted:
            nocc = mol.nelectron // 2
            errw = maxdiff(w, wr)
            x = cp.asarray(td.xy[st - 1][0])
            x /= cp.linalg.norm(x)
            orbo = mf.mo_coeff[:, mf.mo_occ == 2]
            orbv = mf.mo_coeff[:, mf.mo_occ == 0]
            erec = float(abs(nto_gpu.nto_transition_dm(w, c, nocc)
                             - orbo @ x @ orbv.T).max())
            lead = min(abs(float(c[:, i] @ s @ cp.asarray(cr[:, i])))
                       for i in (0, nocc))
            wsum = w.sum()
        else:
            (xa, xb) = td.xy[st - 1][0]
            n2 = float(cp.linalg.norm(xa)**2 + cp.linalg.norm(xb)**2)
            # PySCF scales X by 1/|X|^2 instead of 1/|X|
            errw = max(maxdiff(w[0] / n2, wr[0]), maxdiff(w[1] / n2, wr[1]))
            nocc = [int((mf.mo_occ[i] == 1).sum()) for i in range(2)]
            rec = nto_gpu.nto_transition_dm(w, c, nocc)
            erec = 0.
            norm = n2**.5
            for i, xs in enumerate((xa, xb)):
                orbo = mf.mo_coeff[i][:, mf.mo_occ[i] == 1]
                orbv = mf.mo_coeff[i][:, mf.mo_occ[i] == 0]
                erec = max(erec, float(abs(
                    rec[i] - orbo @ (cp.asarray(xs) / norm) @ orbv.T).max()))
            ia = 0 if w[0][0] >= w[1][0] else 1
            lead = min(abs(float(c[ia][:, i] @ s @ cp.asarray(cr[ia][:, i])))
                       for i in (0, nocc[ia]))
            wsum = w[0].sum() + w[1].sum()
        mu = cp.einsum('xpq,pq->x', r, nto_gpu.transition_dm(td, st)).get()
        emu = maxdiff(abs(mu), abs(td.transition_dipole()[st - 1]))
        ok = errw < 1e-9 and erec < 1e-10 and abs(wsum - 1) < 1e-10 \
            and abs(lead - 1) < 1e-6 and emu < 1e-9
        report(f'{name} {kind} state {st}: NTO weights, pair, rebuild, mu',
               ok, f'{errw:.1e} {abs(lead - 1):.1e} {erec:.1e} {emu:.1e}')


# -------------------------------------------------------------- 6: FOD
def check_fod(label, mol, ref):
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='tpss')
    mf = mf.density_fit(auxbasis='def2-universal-jfit')     # ORCA's RI-J
    mf.conv_tol = 1e-10
    t = time.perf_counter()
    res = fod.fod(mf, fix_spin=bool(mol.spin), verbose=0)
    dt = time.perf_counter() - t
    report(f'{label}: T_el', res['temperature'] == 5000.,
           f'{res["temperature"]:.0f} K')
    err = abs(res['n_fod'] - ref['n_fod'])
    report(f'{label}: N_FOD vs ORCA', err < ref.get('tol', 2e-3),
           f'{res["n_fod"]:.6f} vs {ref["n_fod"]:.6f} ({dt:.1f} s)')
    if 'atom_fod' in ref:
        err = maxdiff(res['atom_fod'], ref['atom_fod'])
        report(f'{label}: per-atom FOD vs ORCA', err < ref.get('tol', 2e-3),
               f'{err:.1e}')
    if 'n_fod_spin' in ref:
        err = maxdiff(res['n_fod_spin'], ref['n_fod_spin'])
        report(f'{label}: N_FOD per spin vs ORCA', err < 2e-3, f'{err:.1e}')
    err = abs(res['atom_fod'].sum() - res['n_fod'])
    report(f'{label}: per-atom FOD sums to N_FOD', err < 1e-10, f'{err:.1e}')


if __name__ == '__main__':
    print('1-3. PySCF parity, sum rules, host Löwdin/Mayer')
    for name in ('water', 'glycine', 'OH/ROHF', 'FeCl4-/UHF', 'CuCl2/UKS'):
        check_pyscf(name)
    print('4. ORCA 6.1.1 and 7.0.0 (HF)')
    for name, ref in ORCA_POP.items():
        check_pyscf(name)
        check_orca(name, ref)
    print('5. NTOs')
    check_nto('water', 'TDA')
    check_nto('water', 'TDDFT')
    check_nto('glycine', 'TDDFT', states=(1, 2))
    check_nto('FeCl4-/UKS', 'TDA', states=(1, 2))
    check_nto('FeCl4-/UKS', 'TDDFT', states=(1, 2))
    print('6. FOD vs ORCA (TPSS/def2-TZVP, 5000 K)')
    for label, (atom, charge, spin, ref) in ORCA_FOD.items():
        if atom.endswith('.xyz'):
            atom = MOLS + atom
        mol = gto.M(atom=atom, charge=charge, spin=spin, basis='def2-tzvp',
                    verbose=0)
        check_fod(label, mol, ref)
    print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
    sys.exit(1 if fails else 0)
