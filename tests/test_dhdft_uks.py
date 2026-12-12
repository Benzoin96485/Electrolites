"""Open-shell double hybrids: DF-UMP2 relaxed density and gradient on a UKS
reference (``electrolites.dfmp2_grad`` + ``electrolites.dhdft``, roadmap
M2 correlation track, item 2).

Neither PySCF nor GPU4PySCF has double-hybrid gradients. The checks are
independent oracles:

1. **Closed-shell limit.** A UKS double hybrid built from the RKS orbitals
   of a closed-shell molecule must give the RKS double-hybrid gradient and
   relaxed density.
2. **Energy.** Compared with the CPU recipe: PySCF UKS with the same DFT
   part, grid and fitting basis, plus PySCF ``dfump2_native`` scaled by
   (c_os, c_ss).
3. **Relaxed density.** Compared with a finite-field dipole, dE/dF =
   tr(P r), of the double-hybrid energy. The FD is a Richardson tableau
   over central differences at 2e-3 and 1e-3 a.u. For the FeCl4- anion it
   uses three levels, 4e-3/2e-3/1e-3: its large higher-order
   hyperpolarisabilities leave about 3e-8 of O(h^4) error after one level.
   A field does not move the integration grid, so this tests the Z-vector
   with the XC kernel. It reports the same three numbers as item 4: the
   correlation part, the total, and the KS floor (tr(D r) against the FD
   of E_KS).
4. **Gradient.** Compared with central finite differences (Richardson,
   4e-3/2e-3 Bohr) with the integration grid frozen: the reference
   geometry's points and weights at every displacement.
   - The analytic gradient has no grid response, so it is exactly the
     derivative of that energy.
   - Displaced SCFs are converged on the host (PySCF) to max |g| < 1e-11,
     because the double-hybrid energy is not variational in the orbitals.
   - Three numbers, as in ``tests/test_dfump2_grad.py``: the correlation
     part (g - g_KS vs the FD of E_corr), the total, and the floor of
     GPU4PySCF's KS gradient against the FD of E_KS.
5. **Bindings and refusals.** The bindings, and the functionals the
   gradient refuses.

    python tests/test_dhdft_uks.py [quick]
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, dft as hdft
from pyscf.mp import dfump2_native
from pyscf.data.elements import chemcore
from gpu4pyscf import dft
from gpu4pyscf.mp import dfump2

from electrolites import dfmp2_grad
from electrolites.dhdft import DoubleHybrid, PARAMETERS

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


WATER = distorted([['O', [0., 0., 0.117]], ['H', [0., 0.757, -0.467]],
                   ['H', [0., -0.757, -0.467]]])
NH2 = distorted([['N', [0., 0., 0.]], ['H', [0., 0.80, 0.62]],
                 ['H', [0., -0.80, 0.62]]])
CH2 = distorted([['C', [0., 0., 0.]], ['H', [0., 0.99, 0.62]],
                 ['H', [0., -0.99, 0.62]]])
FECL4 = distorted(MOLS + 'tmc_fecl4.xyz')
LDA_DH = ('0.5*HF + 0.5*SLATER, 0.75*VWN5', .25, .2)


def params(xc):
    return PARAMETERS[xc] if isinstance(xc, str) else xc


def mol_of(atoms, basis, charge=0, spin=0):
    return gto.M(atom=atoms, basis=basis, charge=charge, spin=spin,
                 verbose=0)


def host_uks(mol, xc_dft, jk, grids=None, dm0=None, field=None):
    """PySCF UKS to max |g| < 1e-11. grids: frozen (coords, weights);
    field: a dipole field added to h_core. Returns (host, device)."""
    mf = hdft.UKS(mol, xc=xc_dft)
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
        raise RuntimeError('host UKS not converged')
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
    mp = dfump2.DFUMP2(mfg, auxbasis=aux, frozen=frozen or None)
    mp.ps, mp.pt = cos, css
    mp.kernel()
    return mp, cos * float(mp.e_corr_os) + css * float(mp.e_corr_ss)


# ------------------------------------------------------------------ 1
print('1. closed-shell limit: UKS double hybrid == RKS double hybrid')
for xc, df, frozen in (('B2PLYP', True, 1), ('PBE0-DH', False, 0)):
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
    d = abs(gr.kernel() - gu.kernel()).max()
    rr = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(dh.mp, True, 1e-10))
    ru = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(mpu, True, 1e-10))
    dd = abs(ru[0] + ru[1] - rr).max()
    report(f'water {xc}, {"DF" if df else "exact"}, frozen={frozen}: '
           'gradient, density', d < 1e-10 and dd < 1e-10,
           f'dG {d:.1e}, dP {dd:.1e}')

# ------------------------------------------------------------------ 2
print('2. energy against the CPU recipe (PySCF UKS + scaled dfump2_native)')
for label, atoms, basis, xc, spin in (('NH2 B2PLYP', NH2, 'cc-pvdz',
                                       'B2PLYP', 1),
                                      ('CH2 triplet PBE0-DH', CH2,
                                       'def2-svp', 'PBE0-DH', 2)):
    aux = 'cc-pvdz-ri' if basis == 'cc-pvdz' else 'def2-svp-ri'
    jk = 'cc-pvdz-jkfit' if basis == 'cc-pvdz' else 'def2-universal-jkfit'
    mol = mol_of(atoms, basis, spin=spin)
    dh = DoubleHybrid(mol, xc, auxbasis=jk, ri_auxbasis=aux)
    dh._scf.grids.atom_grid = GRID
    dh._scf.conv_tol = 1e-12
    dh._scf.conv_tol_grad = 1e-9
    e = dh.kernel()
    mfh = host_uks(mol, params(xc)[0], jk)[0]
    ref = dfump2_native.DFUMP2(mfh, auxbasis=aux)
    ref.ps, ref.pt = params(xc)[1:]
    ref.verbose = 0
    ref.kernel()
    eref = mfh.e_tot + ref.e_corr
    report(f'{label}: E_DH GPU vs host recipe ({type(dh._scf).__name__})',
           abs(e - eref) < 1e-8 and dh.unrestricted,
           f'{abs(e - eref):.1e} (E {e:.10f})')

# ------------------------------------------------------------------ 3
print('3. relaxed density: tr(P r) against the finite-field dE/dF')
H2 = (2e-3, 1e-3)
FF = [('NH2 B2PLYP, DF, cc-pVDZ', NH2, 'cc-pvdz', 'B2PLYP', 'cc-pvdz-jkfit',
       'cc-pvdz-ri', 0, 1, 0, H2),
      ('CH2 triplet PBE0-DH, exact JK, frozen core', CH2, 'def2-svp',
       'PBE0-DH', None, 'def2-svp-ri', 0, 2, -1, H2),
      ('NH2 LDA double hybrid, DF', NH2, 'cc-pvdz', LDA_DH, 'cc-pvdz-jkfit',
       'cc-pvdz-ri', 0, 1, 0, H2),
      ('FeCl4- (S=5/2) B2PLYP, DF, frozen core', FECL4, 'def2-svp',
       'B2PLYP', 'def2-universal-jkfit', 'def2-svp-ri', -1, 5, -1,
       (4e-3, 2e-3, 1e-3))]
if QUICK:
    FF = FF[:2]
ONLY = [a[3:] for a in sys.argv[1:] if a.startswith('ff=')]
if ONLY:                  # diagnosis: only field case k, then stop
    FF = [FF[int(ONLY[0])]]
for label, atoms, basis, xc, jk, aux, charge, spin, frozen, steps in FF:
    mol = mol_of(atoms, basis, charge, spin)
    mfh, mfg = host_uks(mol, params(xc)[0], jk)
    mp, _ = dh_mp(mfg, xc, aux, frozen)
    t = time.perf_counter()
    P = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(mp, True, 1e-10))
    tg = time.perf_counter() - t
    r = mol.intor('int1e_r')
    an = np.einsum('xij,ji->x', r, P[0] + P[1])
    dm0 = mfh.make_rdm1()
    fd = np.zeros((3, 3))           # rows: E_corr, E_DH, E_KS; cols: x
    for x in range(3):
        f = []
        for h in steps:
            es = []
            for sg in (1, -1):
                F = np.zeros(3)
                F[x] = sg * h
                mh, mg = host_uks(mol, params(xc)[0], jk, dm0=dm0, field=F)
                ec = dh_mp(mg, xc, aux, frozen)[1]
                es.append(np.array([ec, mh.e_tot + ec, mh.e_tot]))
            f.append((es[0] - es[1]) / (2 * h))
        fd[:, x] = richardson(f)
    hf = np.einsum('xij,ji->x', r, dm0[0] + dm0[1])
    w = np.max(abs(np.array([an - hf, an, hf]) - fd), axis=1)
    ok = w[0] < 2e-9 and w[1] < max(2e-9, 1.5 * w[2])
    report(label, ok,
           f'corr {w[0]:.1e}, total {w[1]:.1e} (KS floor {w[2]:.1e}); '
           f'|relaxation| {abs(an - hf).max():.1e}; GPU density {tg:.1f} s')

if ONLY:
    sys.exit(1 if fails else 0)

# ------------------------------------------------------------------ 4
print('4. gradient against frozen-grid finite differences')


def fd_check(label, atoms, basis, xc, jk, aux, frozen, comps, charge=0,
             spin=0, tol=2e-9):
    mol = mol_of(atoms, basis, charge, spin)
    mfh, mfg = host_uks(mol, params(xc)[0], jk)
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
        for h in (4e-3, 2e-3):
            es = []
            for sg in (1, -1):
                at = [[s, list(c)] for s, c in atoms]
                at[A][1][x] += sg * h / unit
                m = mol_of(at, basis, charge, spin)
                mh, mg = host_uks(m, params(xc)[0], jk, grids=grids,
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
fd_check('NH2 B2PLYP cc-pVDZ, DF, all 9', NH2, 'cc-pvdz', 'B2PLYP',
         'cc-pvdz-jkfit', 'cc-pvdz-ri', 0, all3(3), spin=1)
fd_check('CH2 triplet PBE0-DH def2-SVP, exact JK, frozen core, all 9', CH2,
         'def2-svp', 'PBE0-DH', None, 'def2-svp-ri', -1, all3(3), spin=2)
if not QUICK:
    fd_check('NH2 LDA double hybrid cc-pVDZ, DF, all 9', NH2, 'cc-pvdz',
             LDA_DH, 'cc-pvdz-jkfit', 'cc-pvdz-ri', 0, all3(3), spin=1)
    fd_check('FeCl4- B2PLYP def2-SVP, DF, frozen core, 8 comps', FECL4,
             'def2-svp', 'B2PLYP', 'def2-universal-jkfit', 'def2-svp-ri',
             -1, [(0, 0), (0, 1), (0, 2), (1, 0), (2, 1), (3, 2), (4, 0),
                  (4, 2)], charge=-1, spin=5)

# ------------------------------------------------------------------ 5
print('5. bindings and refusals')
import electrolites                                             # noqa: E402
electrolites.enable('dfmp2_grad')
mol = mol_of(NH2, 'cc-pvdz', spin=1)
dh = DoubleHybrid(mol, 'B2PLYP', auxbasis='cc-pvdz-jkfit',
                  ri_auxbasis='cc-pvdz-ri')
dh.kernel()
g1 = dh.Gradients().kernel()
g2 = dh.mp.Gradients().kernel()
report('DoubleHybrid(open shell) -> UKS + DFUMP2; Gradients() agree',
       dh.unrestricted and dh._scf.istype('UKS')
       and abs(g1 - g2).max() < 1e-10, f'{abs(g1 - g2).max():.1e}')
for name, xc in (('meta-GGA (TPSS) part', ('0.5*HF + 0.5*TPSS, TPSS',
                                            .25, .25)),
                 ('range-separated part', ('CAMB3LYP', .25, .25))):
    try:
        d = DoubleHybrid(mol, xc, auxbasis='cc-pvdz-jkfit',
                         ri_auxbasis='cc-pvdz-ri')
        d.kernel()
        d.Gradients().kernel()
        report(f'{name} raises', False)
    except NotImplementedError as err:
        report(f'{name} raises', True, str(err)[:60])

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
