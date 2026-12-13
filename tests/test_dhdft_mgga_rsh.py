"""Meta-GGA and range-separated double hybrids: energies, relaxed densities
and gradients on RKS and UKS references (``electrolites.dfmp2_grad`` +
``electrolites.dhdft``, roadmap M2 correlation track, item 4).

Neither PySCF nor GPU4PySCF has double-hybrid gradients. The checks are
independent oracles:

1. **Energies against ORCA 6.1.1.** Every ``PARAMETERS`` entry on water
   (def2-SVP, all electrons, exact SCF integrals, RI-MP2 with def2-SVP/C).
   ORCA ran unpruned grids (IntAcc 8, Lebedev 770; its energies move by
   1e-9 from IntAcc 8 to 9) and, through ``XMuePBE``/``CBetaPBE``, libxc's
   PBE constants instead of its rounded ones. The KS energy and the scaled
   MP2 energy are compared separately. The range-separated entries differ
   from ORCA by 1e-6 in the KS energy: ORCA's short-range B88 and PBE
   exchange are not libxc's ITYH forms to the last digit. Their MP2 parts
   agree to 1.4e-8, the LDA/GGA entries to 1e-8 and the r2SCAN ones to
   6e-8 (ORCA's r2SCAN). The same section checks the GPU
   KS energy of each range-separated entry against PySCF's (fix D16).
2. **Closed-shell limit.** A UKS double hybrid built from the RKS orbitals
   of water gives the RKS gradient and relaxed density.
3. **Relaxed density.** tr(P r) against a Richardson finite-field
   dE/dF (2e-3/1e-3 a.u.). The correlation part, the total and the KS
   floor, as in ``tests/test_dhdft_uks.py``.
4. **Gradient.** Richardson central differences (4e-3/2e-3 Bohr; a third
   level at 1e-3 for the meta-GGAs, whose O(h^4) error is 4e-9 at two
   levels) with the integration grid frozen; displaced SCFs on the host
   to max |g| < 1e-11.
5. **Bindings and refusals.**

    python tests/test_dhdft_mgga_rsh.py [quick]
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, dft as hdft
from pyscf.data.elements import chemcore
from gpu4pyscf import dft
from gpu4pyscf.mp import dfmp2, dfump2

from electrolites import dfmp2_grad, xc_omega
from electrolites.dhdft import DoubleHybrid, PARAMETERS

xc_omega.apply()
fails = []
QUICK = 'quick' in sys.argv[1:]
MOLS = 'benchmarks/molecules/'
GRID = (75, 302)


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:58s} {detail}', flush=True)


def distorted(path_or_atoms, amp=0.05, seed=7):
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
    """octahedral M(H2O)6, each water in a plane through the M-O axis"""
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


WATER = distorted([['O', [0., 0., 0.117]], ['H', [0., 0.757, -0.467]],
                   ['H', [0., -0.757, -0.467]]])
NH2 = distorted([['N', [0., 0., 0.]], ['H', [0., 0.80, 0.62]],
                 ['H', [0., -0.80, 0.62]]])
CH2 = distorted([['C', [0., 0., 0.]], ['H', [0., 0.99, 0.62]],
                 ['H', [0., -0.99, 0.62]]])
FECL4 = distorted(MOLS + 'tmc_fecl4.xyz')
FEAQ = distorted(hexaaqua(), amp=0.03)      # as tests/test_dfump2_grad.py


def params(xc):
    return PARAMETERS[xc] if isinstance(xc, str) else xc


def mol_of(atoms, basis, charge=0, spin=0):
    return gto.M(atom=atoms, basis=basis, charge=charge, spin=spin,
                 verbose=0)


def host_ks(mol, xc_dft, jk, grids=None, dm0=None, field=None):
    """PySCF RKS (closed shell) or UKS to max |g| < 1e-11. grids: frozen
    (coords, weights); field: a dipole field added to h_core. Returns
    (host, device)."""
    mf = (hdft.UKS if mol.spin else hdft.RKS)(mol, xc=xc_dft)
    if jk:
        mf = mf.density_fit(auxbasis=jk)
    mf.grids.atom_grid = GRID
    if grids is not None:
        mf.grids.coords, mf.grids.weights = grids
        mf.grids.non0tab = None
        if hasattr(mf.grids, 'screen_index'):
            mf.grids.screen_index = None
    if field is not None:
        h0 = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
        h1 = h0 + np.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *a: h1
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 300
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf = mf.newton()
        mf.conv_tol_grad = 1e-11
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    if not mf.converged:
        raise RuntimeError('host KS not converged')
    return mf, mf.to_gpu()


def richardson(fs):
    """Richardson tableau over central differences at h, h/2, h/4, ..."""
    for k in range(1, len(fs)):
        fs = [(4 ** k * fs[i + 1] - fs[i]) / (4 ** k - 1)
              for i in range(len(fs) - 1)]
    return fs[0]


def dh_mp(mfg, xc, aux, frozen):
    if frozen == -1:
        frozen = chemcore(mfg.mol)
    _, cos, css = params(xc)
    cls = dfump2.DFUMP2 if mfg.istype('UHF') else dfmp2.DFMP2
    mp = cls(mfg, auxbasis=aux, frozen=frozen or None)
    mp.ps, mp.pt = cos, css
    mp.kernel()
    return mp, cos * float(mp.e_corr_os) + css * float(mp.e_corr_ss)


def spin_sum(p):
    return p[0] + p[1] if p.ndim == 3 else p


# ------------------------------------------------------------------ 1
# ORCA 6.1.1, water (distorted as above), def2-SVP / def2-SVP/C, all
# electrons, NoRI NoCOSX VeryTightSCF, %mp2 RI true, IntAcc 8, AngularGrid
# 7, GridPruning 0, XMuePBE / CBetaPBE = libxc's: (E_KS, scaled E_MP2)
ORCA = {
    'B2PLYP': (-76.22145177644063, -0.064578808),
    'B2GPPLYP': (-76.18709336214795, -0.082206330),
    'MPW2PLYP': (-76.22625934244869, -0.059338748),
    'PBE0-DH': (-76.23678725235118, -0.030105858),
    'B2K-PLYP': (-76.16455679473307, -0.093451507),
    'B2T-PLYP': (-76.20566189181598, -0.072145962),
    'B2NC-PLYP': (-76.11759524523849, -0.118498793),
    'DSD-BLYP/2013': (-76.14661623628501, -0.109035363),
    'DSD-PBEP86/2013': (-76.11346913375553, -0.104893009),
    'DSD-PBEB95': (-76.12981141235163, -0.093044750),
    'REVDSD-PBEP86/2021': (-76.10618513122245, -0.102864318),
    'R2SCAN-CIDH': (-76.24067740148489, -0.038761098),
    'R2SCAN-QIDH': (-76.19149101965425, -0.073900488),
    'R2SCAN0-2': (-76.12571753611743, -0.107345655),
    'R2SCAN0-DH': (-76.25573771899855, -0.029561632),
    'PR2SCAN50': (-76.21561742335743, -0.059020769),
    'PR2SCAN69': (-76.15583527541681, -0.098390494),
    'WB2PLYP': (-76.15963259026387, -0.059690082),
    'WB2GP-PLYP': (-76.14145870724113, -0.078059818),
    'WB88PP86': (-76.13948120211792, -0.091934696),
    'WPBEPP86': (-76.17085633841239, -0.104047187),
    'RSX-QIDH': (-76.13926915056572, -0.070723344),
    'RSX-0DH': (-76.18200499825936, -0.027503869),
    # ORCA rounds these two; checked with its own coefficients
    'PBE-QIDH': (-76.17341067997211, -0.073983580),
    'PBE0-2': (-76.11957192861048, -0.108083901),
}
ORCA_XC = {'PBE-QIDH': ('0.69*HF + 0.31*PBE, 0.67*PBE', .33, .33),
           'PBE0-2': ('0.7937*HF + 0.2063*PBE, 0.5*PBE', .5, .5)}
RSH = ('WB2PLYP', 'WB2GP-PLYP', 'WB88PP86', 'WPBEPP86', 'RSX-QIDH',
       'RSX-0DH')

print('1. energies against ORCA 6.1.1 (water, def2-SVP)')
report('every PARAMETERS entry has an ORCA reference',
       set(PARAMETERS) == set(ORCA), ', '.join(sorted(set(PARAMETERS)
                                                      ^ set(ORCA))))
mol = mol_of(WATER, 'def2-svp')        # ORCA read it to 12 decimals
worst = {}
cpu_gpu = 0.
for name, (eks_ref, ec_ref) in ORCA.items():
    xc = ORCA_XC.get(name, name)
    dh = DoubleHybrid(mol, xc, density_fit=False, ri_auxbasis='def2-svp-ri')
    dh._scf.grids.atom_grid = (150, 974)
    dh._scf.grids.prune = None
    dh._scf.conv_tol = 1e-12
    dh.kernel()
    dks = abs(dh._scf.e_tot - eks_ref)
    dec = abs(dh.e_corr - ec_ref)
    kind = ('range-separated' if name in RSH else 'meta-GGA'
            if 'SCAN' in name or 'B95' in name else 'LDA/GGA')
    w = worst.setdefault(kind, [0., 0., ''])
    if dks > w[0]:
        w[0], w[2] = dks, name
    w[1] = max(w[1], dec)
    if name in RSH:
        mh = hdft.RKS(mol, xc=params(name)[0])
        mh.grids.atom_grid = (150, 974)
        mh.grids.prune = None
        mh.conv_tol = 1e-12
        cpu_gpu = max(cpu_gpu, abs(mh.kernel() - dh._scf.e_tot))
for kind, tol_ks in (('LDA/GGA', 3e-8), ('meta-GGA', 1e-7),
                     ('range-separated', 3e-6)):
    dks, dec, name = worst[kind]
    report(f'{kind}: E_KS, E_MP2 (worst entry {name})',
           dks < tol_ks and dec < 3e-8, f'{dks:.1e}, {dec:.1e}')
report('range-separated E_KS: GPU (fix D16) vs PySCF, same grid',
       cpu_gpu < 1e-9, f'{cpu_gpu:.1e}')
for name, xc in ORCA_XC.items():
    e1 = DoubleHybrid(mol, name, density_fit=False,
                      ri_auxbasis='def2-svp-ri')
    e2 = DoubleHybrid(mol, xc, density_fit=False, ri_auxbasis='def2-svp-ri')
    for d in (e1, e2):
        d._scf.grids.atom_grid = (150, 974)
        d._scf.grids.prune = None
        d._scf.conv_tol = 1e-12
    print(f'       {name}: the paper\'s exact coefficients (PARAMETERS) vs '
          f'ORCA\'s rounded ones: {e1.kernel() - e2.kernel():+.2e} Eh')

# ------------------------------------------------------------------ 2
print('2. closed-shell limit: UKS double hybrid == RKS double hybrid')
for xc, df, frozen in (('R2SCAN-QIDH', True, 1), ('WB2PLYP', False, 0),
                       ('RSX-QIDH', True, 0)):
    mol = mol_of(WATER, 'cc-pvdz')
    dh = DoubleHybrid(mol, xc, density_fit=df, auxbasis='cc-pvdz-jkfit',
                      ri_auxbasis='cc-pvdz-ri', frozen=frozen or None)
    dh._scf.grids.atom_grid = GRID
    dh._scf.conv_tol = 1e-12
    dh._scf.conv_tol_grad = 1e-9
    dh.kernel()
    mfr = dh._scf
    mfu = dft.UKS(mol, xc=mfr.xc)
    if df:
        mfu = mfu.density_fit(auxbasis='cc-pvdz-jkfit')
    mfu.grids = mfr.grids
    C = cp.asarray(mfr.mo_coeff)
    occ = cp.asarray(mfr.mo_occ) / 2
    mfu.mo_coeff = cp.stack([C, C])
    mfu.mo_energy = cp.stack([cp.asarray(mfr.mo_energy)] * 2)
    mfu.mo_occ = cp.stack([occ, occ])
    mfu.e_tot, mfu.converged = mfr.e_tot, True
    mpu, _ = dh_mp(mfu, xc, 'cc-pvdz-ri', frozen)
    gr, gu = dfmp2_grad.Gradients(dh.mp), dfmp2_grad.Gradients(mpu)
    gr.z_tol = gu.z_tol = 1e-10
    gr, gu = gr.kernel(), gu.kernel()
    # GPU4PySCF's own DF range-separated SCF gradients differ by 4e-10
    # between RKS and UKS (global hybrids: 1e-12), so the second-order
    # part, ours, is compared
    gsr = cp.asnumpy(mfr.nuc_grad_method().kernel())
    gsu = cp.asnumpy(mfu.nuc_grad_method().kernel())
    d = abs((gr - gsr) - (gu - gsu)).max()
    rr = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(dh.mp, True, 1e-10))
    ru = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(mpu, True, 1e-10))
    dd = abs(ru[0] + ru[1] - rr).max()
    report(f'water {xc}, {"DF" if df else "exact"}, frozen={frozen}: '
           'gradient, density', d < 1e-10 and dd < 1e-10,
           f'dG {d:.1e}, dP {dd:.1e} (SCF gradients: {abs(gsr - gsu).max():.0e})')

# ------------------------------------------------------------------ 3
print('3. relaxed density: tr(P r) against the finite-field dE/dF')
H2 = (2e-3, 1e-3)
FF = [('water R2SCAN-QIDH, DF, frozen core', WATER, 'cc-pvdz', 0,
       'R2SCAN-QIDH', 'cc-pvdz-jkfit', 'cc-pvdz-ri', -1),
      ('NH2 wB2PLYP, DF', NH2, 'cc-pvdz', 1, 'WB2PLYP', 'cc-pvdz-jkfit',
       'cc-pvdz-ri', 0),
      ('CH2 triplet PR2SCAN50, exact JK', CH2, 'def2-svp', 2, 'PR2SCAN50',
       None, 'def2-svp-ri', 0),
      ('water RSX-QIDH, exact JK, frozen core', WATER, 'cc-pvdz', 0,
       'RSX-QIDH', None, 'cc-pvdz-ri', -1)]
if QUICK:
    FF = FF[:2]
for label, atoms, basis, spin, xc, jk, aux, frozen in FF:
    mol = mol_of(atoms, basis, spin=spin)
    mfh, mfg = host_ks(mol, params(xc)[0], jk)
    mp, _ = dh_mp(mfg, xc, aux, frozen)
    t = time.perf_counter()
    P = spin_sum(cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(mp, True, 1e-10)))
    tg = time.perf_counter() - t
    r = mol.intor('int1e_r')
    an = np.einsum('xij,ji->x', r, P)
    dm0 = mfh.make_rdm1()
    fd = np.zeros((3, 3))           # rows: E_corr, E_DH, E_KS; cols: x
    for x in range(3):
        f = []
        for h in H2:
            es = []
            for sg in (1, -1):
                F = np.zeros(3)
                F[x] = sg * h
                mh, mg = host_ks(mol, params(xc)[0], jk, dm0=dm0, field=F)
                ec = dh_mp(mg, xc, aux, frozen)[1]
                es.append(np.array([ec, mh.e_tot + ec, mh.e_tot]))
            f.append((es[0] - es[1]) / (2 * h))
        fd[:, x] = richardson(f)
    hf = np.einsum('xij,ji->x', r, spin_sum(dm0))
    w = np.max(abs(np.array([an - hf, an, hf]) - fd), axis=1)
    ok = w[0] < 2e-9 and w[1] < max(2e-9, 1.5 * w[2])
    report(label, ok,
           f'corr {w[0]:.1e}, total {w[1]:.1e} (KS floor {w[2]:.1e}); '
           f'|relaxation| {abs(an - hf).max():.1e}; GPU density {tg:.1f} s')

# ------------------------------------------------------------------ 4
print('4. gradient against frozen-grid finite differences')


def fd_check(label, atoms, basis, xc, jk, aux, frozen, comps, charge=0,
             spin=0, steps=(4e-3, 2e-3), tol=2e-9):
    mol = mol_of(atoms, basis, charge, spin)
    mfh, mfg = host_ks(mol, params(xc)[0], jk)
    grids = (mfh.grids.coords.copy(), mfh.grids.weights.copy())
    mp, ec0 = dh_mp(mfg, xc, aux, frozen)
    t = time.perf_counter()
    g = dfmp2_grad.Gradients(mp)
    g.z_tol = 1e-10
    an = g.kernel()
    tg = time.perf_counter() - t
    g_ks = cp.asnumpy(mfg.nuc_grad_method().kernel())
    w = np.zeros(3)                        # correlation, total, KS floor
    unit = 1 / 0.52917721092
    dm0 = mfh.make_rdm1()
    for A, x in comps:
        f = []
        for h in steps:
            es = []
            for sg in (1, -1):
                at = [[s, list(c)] for s, c in atoms]
                at[A][1][x] += sg * h / unit
                m = mol_of(at, basis, charge, spin)
                mh, mg = host_ks(m, params(xc)[0], jk, grids=grids,
                                 dm0=dm0)
                ec = dh_mp(mg, xc, aux, frozen)[1]
                es.append(np.array([ec, mh.e_tot + ec, mh.e_tot]))
            f.append((es[0] - es[1]) / (2 * h))
        fd = richardson(f)
        w = np.maximum(w, abs(np.array([an[A, x] - g_ks[A, x],
                                        an[A, x], g_ks[A, x]]) - fd))
    ok = w[0] < tol and w[1] < max(tol, 1.5 * w[2])
    report(label, ok,
           f'corr {w[0]:.1e}, total {w[1]:.1e} (KS floor {w[2]:.1e}), '
           f'{len(comps)} comps, max |g| {abs(an).max():.3f}, '
           f'gradient {tg:.1f} s')


all3 = lambda n: [(A, x) for A in range(n) for x in range(3)]   # noqa: E731
H3 = (4e-3, 2e-3, 1e-3)
fd_check('water wB2PLYP cc-pVDZ, exact JK, all 9', WATER, 'cc-pvdz',
         'WB2PLYP', None, 'cc-pvdz-ri', 0, all3(3))
fd_check('NH2 RSX-QIDH cc-pVDZ, DF, all 9', NH2, 'cc-pvdz', 'RSX-QIDH',
         'cc-pvdz-jkfit', 'cc-pvdz-ri', 0, all3(3), spin=1)
fd_check('water R2SCAN-QIDH cc-pVDZ, DF, frozen core, all 9', WATER,
         'cc-pvdz', 'R2SCAN-QIDH', 'cc-pvdz-jkfit', 'cc-pvdz-ri', -1,
         all3(3), steps=H3)
fd_check('CH2 triplet DSD-PBEB95 def2-SVP, exact JK, all 9', CH2,
         'def2-svp', 'DSD-PBEB95', None, 'def2-svp-ri', 0, all3(3),
         spin=2, steps=H3)
if not QUICK:
    fd_check('FeCl4- wB2GP-PLYP def2-SVP, DF, frozen core, 8 comps', FECL4,
             'def2-svp', 'WB2GP-PLYP', 'def2-universal-jkfit',
             'def2-svp-ri', -1, [(0, 0), (0, 1), (0, 2), (1, 0), (2, 1),
                                 (3, 2), (4, 0), (4, 2)], charge=-1, spin=5)
    fd_check('[Fe(H2O)6]3+ PR2SCAN69 def2-SVP, DF, frozen core, 6 comps',
             FEAQ, 'def2-svp', 'PR2SCAN69', 'def2-universal-jkfit',
             'def2-svp-ri', -1, [(0, 0), (0, 2), (1, 1), (2, 2), (5, 0),
                                 (9, 1)], charge=3, spin=5, steps=H3)

# ------------------------------------------------------------------ 5
print('5. bindings and refusals')
import electrolites                                             # noqa: E402
electrolites.enable('dfmp2_grad')
mol = mol_of(NH2, 'cc-pvdz', spin=1)
dh = DoubleHybrid(mol, 'WB2PLYP', auxbasis='cc-pvdz-jkfit',
                  ri_auxbasis='cc-pvdz-ri')
dh.kernel()
g1 = dh.Gradients().kernel()
g2 = dh.mp.Gradients().kernel()
report('DoubleHybrid(wB2PLYP, open shell) -> UKS; Gradients() agree',
       dh.unrestricted and abs(g1 - g2).max() < 1e-10,
       f'{abs(g1 - g2).max():.1e}')
try:
    d = DoubleHybrid(mol, ('WB97X_V', .25, .25), auxbasis='cc-pvdz-jkfit',
                     ri_auxbasis='cc-pvdz-ri')
    d.kernel()
    d.Gradients().kernel()
    report('NLC (wB97X-V) part raises', False)
except NotImplementedError as err:
    report('NLC (wB97X-V) part raises', True, str(err)[:60])

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
