"""Density-fitted open-shell CCSD and CCSD(T) energies on the GPU
(``electrolites.dfuccsd``, ``electrolites.uccsd_t_gpu``; roadmap M2
correlation track item 7, plan row E01).

The references are PySCF's CPU ``pyscf.cc.dfuccsd.UCCSD`` and
``pyscf.cc.uccsd_t``, run in the same orbitals with the same RI basis.
PySCF's UCCSD(T) convention was checked separately against ORCA 7
(conventional UHF-CCSD(T) of NH2, docs/M2_DFUCCSD.md). The checks:

1. **Amplitudes and energy against PySCF DF-UCCSD.**
   - NH2 (cc-pVDZ): exact UHF, all electrons; exact ROHF, frozen 1s
     (semicanonical orbitals). The ROHF energy is also compared with
     PySCF's UCCSD in the original ROHF orbitals, which checks the
     invariance.
   - CH2 triplet (cc-pVDZ): DF-UHF, frozen 1s; DF-ROHF, all electrons.
   - FeCl4- (S = 5/2, def2-SVP): DF-UHF, frozen core.
   - Full mode adds [Fe(H2O)6]3+ (S = 5/2, def2-SVP, 19 atoms, frozen
     core) on a DF-ROHF: the second size and second metal complex. PySCF's
     CPU DF-UCCSD takes tens of minutes here. So one PySCF
     ``update_amps`` and ``energy`` on the GPU amplitudes show they solve
     PySCF's equations.
2. **(T) against PySCF's ``uccsd_t``** on the GPU amplitudes and PySCF's
   integrals, for every case of 1 except [Fe(H2O)6]3+.
3. **Closed-shell limit.** DF-UCCSD(T) on a closed-shell UHF against the
   restricted GPU code (``DFCCSD``, item 5).
4. **Refusals.**

    python tests/test_dfuccsd.py [quick]     # quick: no [Fe(H2O)6]3+
"""
import sys
import time

import numpy as np

from pyscf import gto, df
from pyscf import scf as hscf
from pyscf.cc import dfuccsd as hdfuccsd
from pyscf.cc import uccsd_t
from pyscf.data.elements import chemcore

from electrolites.dfuccsd import DFUCCSD, STATS          # noqa: E402

fails = []
QUICK = 'quick' in sys.argv[1:]
MOLS = 'benchmarks/molecules/'


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:58s} {detail}', flush=True)


def distorted(path_or_atoms, amp=0.05, seed=7):
    """atoms (from an xyz file or a list), each displaced by up to amp
    Angstrom, so that no symmetry protects a wrong term"""
    if isinstance(path_or_atoms, str):
        lines = open(path_or_atoms).read().splitlines()[2:]
        atoms = [[ln.split()[0], [float(x) for x in ln.split()[1:4]]]
                 for ln in lines if ln.strip()]
    else:
        atoms = [[s, list(c)] for s, c in path_or_atoms]
    rng = np.random.default_rng(seed)
    for a in atoms:
        a[1] = list(np.asarray(a[1]) + rng.uniform(-amp, amp, 3))
    return atoms


def hexaaqua(metal='Fe', r=2.0, roh=0.97, hoh=105.):
    """octahedral M(H2O)6, each water in a plane through the M-O axis (as
    tests/test_dfump2_grad.py)"""
    th = np.radians(hoh / 2)
    atoms = [[metal, [0., 0., 0.]]]
    for u, v in ((0, 1), (1, 2), (2, 0)):
        for sgn in (1, -1):
            o = np.zeros(3)
            o[u] = sgn * r
            atoms.append(['O', list(o)])
            for s2 in (1, -1):
                h = o.copy()
                h[u] += sgn * roh * np.cos(th)
                h[v] += s2 * roh * np.sin(th)
                atoms.append(['H', list(h)])
    return atoms


NH2 = distorted([['N', [0., 0., 0.]], ['H', [0., 0.80, 0.62]],
                 ['H', [0., -0.80, 0.62]]])
CH2 = distorted([['C', [0., 0., 0.]], ['H', [0., 0.99, 0.62]],
                 ['H', [0., -0.99, 0.62]]])
WATER = distorted([['O', [0., 0., 0.117]], ['H', [0., 0.757, -0.467]],
                   ['H', [0., -0.757, -0.467]]])
FECL4 = distorted(MOLS + 'tmc_fecl4.xyz')
FEAQ = distorted(hexaaqua(), amp=0.03)


def host_scf(mol, rohf=False, jk=None):
    """PySCF UHF (or ROHF from the UHF density) to max |g| < 1e-10, and
    its device copy"""
    def build(cls):
        m = cls(mol)
        if jk:
            m = m.density_fit(auxbasis=jk)
        m.conv_tol, m.conv_tol_grad, m.max_cycle = 1e-12, 1e-10, 300
        return m
    mf = build(hscf.UHF)
    mf.kernel()
    if rohf:
        dm = mf.make_rdm1()
        mf = build(hscf.ROHF)
        mf.kernel(dm0=dm)
    if not mf.converged:
        mf = mf.newton()
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    g = abs(mf.get_grad(mf.mo_coeff, mf.mo_occ)).max()
    assert g < 1e-8, f'host SCF not converged (max |g| {g:.1e})'
    return mf, mf.to_gpu()


def gpu_cc(mfg, frozen, tight=True, tol=None):
    mc = DFUCCSD(mfg, frozen=frozen or None)
    mc.conv_tol = 1e-11 if tight else 1e-10
    mc.conv_tol_normt = 1e-9 if tight else 1e-8
    if tol:
        mc.conv_tol, mc.conv_tol_normt = tol
    mc.max_cycle = 200          # NH2 needs ~70 cycles (PySCF too)
    mc.verbose = 0
    t = time.perf_counter()
    mc.kernel()
    assert mc.converged
    return mc, time.perf_counter() - t


def host_ref(mfh, mc, frozen, tight=True):
    """PySCF CPU DF-UCCSD in the GPU run's orbitals and RI basis"""
    mfu = hscf.addons.convert_to_uhf(mfh) if mfh.istype('ROHF') else mfh
    r = hdfuccsd.UCCSD(mfu, frozen=frozen or None, mo_coeff=mc.mo_coeff,
                       mo_occ=mc.mo_occ)
    r.with_df = df.DF(mfh.mol, auxbasis=df.make_auxbasis(mfh.mol,
                                                         mp2fit=True))
    r.conv_tol = mc.conv_tol
    r.conv_tol_normt = mc.conv_tol_normt
    r.max_cycle = 200
    r.verbose = 0
    return r


# ------------------------------------------------------------------ 1, 2
print('1. Amplitudes and energy against PySCF DF-UCCSD; 2. (T) against '
      'PySCF uccsd_t')
cases = [
    ('NH2 cc-pVDZ, exact UHF, all electrons', NH2, 'cc-pvdz', 0, 1,
     False, None, 0),
    ('NH2 cc-pVDZ, exact ROHF, frozen 1s', NH2, 'cc-pvdz', 0, 1, True,
     None, 1),
    ('CH2 (S=1) cc-pVDZ, DF-UHF, frozen 1s', CH2, 'cc-pvdz', 0, 2, False,
     'cc-pvdz-jkfit', 1),
    ('CH2 (S=1) cc-pVDZ, DF-ROHF, all electrons', CH2, 'cc-pvdz', 0, 2,
     True, 'cc-pvdz-jkfit', 0),
    ('FeCl4- (S=5/2) def2-SVP, DF-UHF, frozen core', FECL4, 'def2-svp', -1,
     5, False, 'def2-universal-jkfit', -1),
]
for label, atoms, basis, charge, spin, rohf, jk, frozen in cases:
    mol = gto.M(atom=atoms, basis=basis, charge=charge, spin=spin,
                verbose=0)
    if frozen == -1:
        frozen = chemcore(mol)
    mfh, mfg = host_scf(mol, rohf, jk)
    mc, tg = gpu_cc(mfg, frozen)
    r = host_ref(mfh, mc, frozen)
    t = time.perf_counter()
    r.kernel()
    th = time.perf_counter() - t
    de = abs(mc.e_corr - r.e_corr)
    dt = max(float(abs(x - y).max()) for x, y in zip(mc.t1 + mc.t2,
                                                     r.t1 + r.t2))
    report(f'{label}: E_corr', de < 1e-9,
           f'{de:.1e} (GPU {tg:.1f} s, {STATS["cycles"]} cycles; PySCF '
           f'{th:.1f} s)')
    report(f'{label}: amplitudes', dt < 1e-7, f'{dt:.1e}')
    if rohf and jk is None:
        r0 = hdfuccsd.UCCSD(hscf.addons.convert_to_uhf(mfh),
                            frozen=frozen or None)
        r0.conv_tol, r0.conv_tol_normt, r0.verbose = 1e-11, 1e-9, 0
        r0.max_cycle = 200
        r0.kernel()
        d0 = abs(r0.e_corr - mc.e_corr)
        report(f'{label}: E_corr = PySCF in ROHF orbitals', d0 < 1e-9,
               f'{d0:.1e}')
    t = time.perf_counter()
    et = mc.ccsd_t()
    tt = time.perf_counter() - t
    eris = r.ao2mo()
    t = time.perf_counter()
    et_h = uccsd_t.kernel(r, eris, mc.t1, mc.t2, verbose=0)
    th = time.perf_counter() - t
    report(f'{label}: E(T)', abs(et - et_h) < 1e-11,
           f'{abs(et - et_h):.1e} (E(T) {et:.10f}; GPU {tt:.2f} s, '
           f'PySCF {th:.1f} s)')
    eris = r = None

if not QUICK:
    label = '[Fe(H2O)6]3+ (S=5/2) def2-SVP, DF-ROHF, frozen core'
    mol = gto.M(atom=FEAQ, basis='def2-svp', charge=3, spin=5, verbose=0)
    frozen = chemcore(mol)
    mfh, mfg = host_scf(mol, True, 'def2-universal-jkfit')
    mc, tg = gpu_cc(mfg, frozen, tight=False)
    r = host_ref(mfh, mc, frozen, tight=False)
    eris = r.ao2mo()
    t = time.perf_counter()
    t1n, t2n = r.update_amps(mc.t1, mc.t2, eris)
    th = time.perf_counter() - t
    res = max(float(abs(x - y).max()) for x, y in zip(t1n + t2n,
                                                      mc.t1 + mc.t2))
    report(f'{label}: PySCF update_amps on GPU amplitudes', res < 1e-7,
           f'{res:.1e} (GPU {tg:.1f} s, {STATS["cycles"]} cycles; one '
           f'PySCF update {th:.1f} s)')
    de = abs(r.energy(mc.t1, mc.t2, eris) - mc.e_corr)
    report(f'{label}: PySCF energy of GPU amplitudes', de < 1e-10,
           f'{de:.1e}')
    t = time.perf_counter()
    et = mc.ccsd_t()
    report(f'{label}: E(T) (GPU)', np.isfinite(et),
           f'{et:.10f} ({time.perf_counter() - t:.1f} s; PySCF CPU in '
           f'docs/M2_DFUCCSD.md)')
    eris = r = None

# ------------------------------------------------------------------ 3
print('3. Closed-shell limit against the restricted GPU code')
from electrolites.dfccsd import DFCCSD                    # noqa: E402
import electrolites                                       # noqa: E402
electrolites.enable('ccsd_t')
mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
mrh = hscf.RHF(mol)
mrh.conv_tol, mrh.conv_tol_grad = 1e-12, 1e-10
mrh.kernel()
rc = DFCCSD(mrh.to_gpu(), frozen=1)
rc.conv_tol, rc.conv_tol_normt, rc.max_cycle, rc.verbose = (1e-13, 1e-11,
                                                            200, 0)
rc.kernel()
et_r = rc.ccsd_t()
mc, _ = gpu_cc(hscf.addons.convert_to_uhf(mrh).to_gpu(), 1,  # same orbitals
               tol=(1e-13, 1e-11))
et = mc.ccsd_t()
report('water cc-pVDZ, frozen 1s: E_corr, UHF vs RHF code',
       abs(mc.e_corr - rc.e_corr) < 1e-11,
       f'{abs(mc.e_corr - rc.e_corr):.1e}')
report('water cc-pVDZ, frozen 1s: E(T), UHF vs RHF code',
       abs(et - et_r) < 1e-12, f'{abs(et - et_r):.1e}')

# ------------------------------------------------------------------ 4
print('4. Refusals')
mol = gto.M(atom=NH2, basis='cc-pvdz', spin=1, verbose=0)
for label, fn in (
        ('RHF reference refused',
         lambda: DFUCCSD(hscf.RHF(gto.M(atom=WATER, basis='sto-3g',
                                        verbose=0)).to_gpu())),
        ('UKS reference refused',
         lambda: DFUCCSD(mol.UKS(xc='pbe').to_gpu())),
        ('ROHF with a list of frozen orbitals refused',
         lambda: DFUCCSD(host_scf(mol, True)[1], frozen=[0]))):
    try:
        fn()
        report(label, False, 'no exception')
    except NotImplementedError:
        report(label, True)

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails
                                       else ''))
sys.exit(1 if fails else 0)
