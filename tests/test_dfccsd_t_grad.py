"""Density-fitted closed-shell CCSD(T) analytic nuclear gradients on the GPU
(``electrolites.dfccsd_t`` + ``electrolites.dfccsd``, roadmap M2
correlation track, item 6).

PySCF has a 6-index CCSD(T) Λ and response-density reference
(``cc.ccsd_t_lambda_slow``, ``cc.ccsd_t_rdm_slow``) but no DF-CCSD(T)
gradient. The checks:

1. **(T) Lagrangian against PySCF's 6-index code.** On PySCF's own DF
   integrals (water+Ne, cc-pVDZ, frozen 1s): E(T); the Λ source terms;
   and the (T) increments of doo, dvv, dvo, dovov, dooov, dovvv. Run with
   one b per slab and with whole-triangle slabs. E(T) is also checked
   against the GPU (T) energy kernel for [CuCl2]-.
2. **CCSD(T) Λ against PySCF.** The GPU Λ with the (T) sources vs
   ``ccsd_t_lambda_slow`` (same RI basis; exact and DF-SCF). The energy
   from the response densities must reproduce E_corr + E(T).
3. **Gradient against finite differences.** Richardson central differences
   (4e-3/2e-3 Bohr) of E_CCSD(T); the displaced SCFs run on the host to
   |g| < 1e-11 (Newton to 1e-10 where DIIS stalls). As in
   ``test_dfccsd_grad``, the correlation part (gradient minus
   GPU4PySCF's SCF gradient, against FD of E_corr + E(T)) is held to 1e-8.
   The total is printed with the SCF gradient's own FD floor.
   Cases:
   - water (cc-pVDZ): exact SCF, all electrons; DF-SCF, frozen 1s;
   - closed-shell [CuCl2]- (def2-SVP, frozen core, DF-SCF);
   - full mode adds [Zn(H2O)6]2+ (def2-SVP, frozen core, DF-SCF), the
     second size and second metal complex, on three components.

    python tests/test_dfccsd_t_grad.py [quick]    # quick: no [Zn(H2O)6]2+
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, df
from pyscf.cc import dfccsd as hdfccsd
from pyscf.cc import ccsd_rdm, ccsd_t_lambda_slow, ccsd_t_rdm_slow
from pyscf.data.elements import chemcore

import electrolites
electrolites.enable('ccsd_t')
from electrolites import dfccsd_t                        # noqa: E402
from electrolites.dfccsd import DFCCSD                   # noqa: E402

from pyscf import scf as hscf                             # noqa: E402

fails = []
QUICK = 'quick' in sys.argv[1:]
MOLS = 'benchmarks/molecules/'
TOL_G = 1e-8
BOHR = 0.52917721092


# helpers as in tests/test_dfccsd_grad.py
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


def hexaaqua(metal='Zn', r=2.09, roh=0.97, hoh=105.):
    """octahedral M(H2O)6, each water in a plane through the M-O axis (as
    tests/test_dhdft_mgga_rsh.py)"""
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


WATER = [['O', [0, 0.01, 0.117]], ['H', [0.02, 0.757, -0.467]],
         ['H', [-0.01, -0.757, -0.43]]]
WATER_NE = WATER + [['Ne', [0.3, 2.1, 1.0]]]
CUCL2 = distorted(MOLS + 'tmc_cucl2.xyz', amp=0.03)


def host_rhf(mol, jk, dm0=None):
    mf = hscf.RHF(mol)
    if jk:
        mf = mf.density_fit(auxbasis=jk)
    # E is converged to 1e-12 (a 2500 Eh energy resolves only ~6e-13) and
    # the orbital gradient norm to 1e-11 (1e-10 if DIIS stalls and Newton
    # takes over): the CC energy is linear in the orbital error
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 300
    mf.kernel(dm0=dm0)
    if not mf.converged:            # DIIS can creep below 1e-8
        mf = mf.newton()
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    if not mf.converged:
        raise RuntimeError('host RHF not converged')
    return mf


def gpu_cc(mf, frozen, tight=True):
    mc = DFCCSD(mf.to_gpu(), frozen=frozen or None)
    mc.conv_tol = 1e-13 if tight else 1e-12
    mc.conv_tol_normt = 1e-11 if tight else 1e-10
    mc.max_cycle = 300          # water+Ne converges slowly (ratio 0.88)
    mc.kernel()
    assert mc.converged
    return mc



# ------------------------------------------------------------------ 1
print('1. (T) Lagrangian against PySCF ccsd_t_lambda_slow / ccsd_t_rdm_slow')
mol = gto.M(atom=WATER_NE, basis='cc-pvdz', verbose=0)
mf = host_rhf(mol, None)
mh = hdfccsd.RCCSD(mf, frozen=1)
mh.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
mh.conv_tol, mh.conv_tol_normt, mh.max_cycle = 1e-12, 1e-10, 300
mh.kernel()
eris = mh.ao2mo()
t1, t2 = mh.t1, mh.t2
no, nv = t1.shape
eia = eris.mo_energy[:no, None] - eris.mo_energy[None, no:]
imds = ccsd_t_lambda_slow.make_intermediates(mh, t1, t2, eris)
l1, l2 = mh.solve_lambda()
d1c = ccsd_rdm._gamma1_intermediates(mh, t1, t2, l1, l2)
d1t = ccsd_t_rdm_slow._gamma1_intermediates(mh, t1, t2, l1, l2, eris,
                                            for_grad=True)
d2c = ccsd_rdm._gamma2_intermediates(mh, t1, t2, l1, l2)
d2t = ccsd_t_rdm_slow._gamma2_intermediates(mh, t1, t2, l1, l2, eris)
ref = dict(
    e_t=mh.ccsd_t(),
    l1_src=imds.l1_t * eia,
    l2_src=imds.l2_t * (eia[:, None, :, None] + eia[None, :, None, :]),
    goo=-2 * (d1t[0] - d1c[0]), gvv=2 * (d1t[3] - d1c[3]),
    dvo=d1t[2] - d1c[2],
    dovov=np.asarray(d2t[0]) - np.asarray(d2c[0]),
    dovvv=np.asarray(d2t[6]) - np.asarray(d2c[6]),
    dooov=np.asarray(d2t[7]) - np.asarray(d2c[7]))
ints = (np.asarray(eris.get_ovvv()), np.asarray(eris.ovoo),
        np.asarray(eris.ovov), eris.fock)
for nb, lab in ((1, 'one b per slab'), (None, 'default slabs')):
    t = time.perf_counter()
    out = dfccsd_t.lagrangian(t1, t2, *ints, keep_dovvv=True, nb=nb)
    tt = time.perf_counter() - t
    worst = max(float(abs(cp.asnumpy(out[k]) - ref[k]).max()
                      / max(1., abs(ref[k]).max()))
                for k in ref if k != 'e_t')
    de = abs(out['e_t'] - ref['e_t'])
    report(f'water+Ne frozen 1s, {lab}: E(T)', de < 1e-12,
           f'{de:.1e} (E(T) {ref["e_t"]:.10f}; {tt:.1f} s, '
           f'nb {dfccsd_t.STATS["nb"]})')
    report(f'water+Ne frozen 1s, {lab}: sources and densities',
           worst < 1e-12, f'{worst:.1e} (8 blocks)')

molc = gto.M(atom=CUCL2, basis='def2-svp', charge=-1, verbose=0)
mfc = host_rhf(molc, 'def2-universal-jkfit')
mcc = gpu_cc(mfc, chemcore(molc), tight=False)
et = mcc.ccsd_t()
from electrolites.dfccsd import _triples                 # noqa: E402
dfi = mcc._build_df()
c = dfi.ri.fit(dfi.ri.raw(dfi.C, dfi.C))[1]
t = time.perf_counter()
out = _triples(mcc, c, None)
report('[CuCl2]- def2-SVP: E(T) vs the GPU (T) energy kernel',
       abs(out['e_t'] - et) < 1e-12,
       f'{abs(out["e_t"] - et):.1e} ({time.perf_counter() - t:.1f} s)')
out = c = None

# ------------------------------------------------------------------ 2
print('2. CCSD(T) Λ against PySCF ccsd_t_lambda_slow')


def lambda_t(label, atoms, jk, frozen):
    mol = gto.M(atom=atoms, basis='cc-pvdz', verbose=0)
    mf = host_rhf(mol, jk)
    mc = gpu_cc(mf, frozen)
    g = mc.Gradients(ccsd_t=True)
    g.z_tol = 1e-10
    t = time.perf_counter()
    g.kernel()
    tg = time.perf_counter() - t
    mh = hdfccsd.RCCSD(mf, frozen=frozen or None)
    mh.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    mh.conv_tol, mh.conv_tol_normt, mh.max_cycle = 1e-12, 1e-10, 300
    mh.kernel()
    t = time.perf_counter()
    conv, l1, l2 = ccsd_t_lambda_slow.kernel(mh, mh.ao2mo(), mh.t1, mh.t2,
                                             max_cycle=300, tol=1e-10,
                                             verbose=0)
    th = time.perf_counter() - t
    dl = max(abs(cp.asnumpy(mc.l1) - l1).max(),
             abs(cp.asnumpy(mc.l2) - l2).max())
    report(f'{label}: l1, l2', conv and dl < 1e-8,
           f'{dl:.1e} (GPU (T) gradient {tg:.1f} s; host Λ(T) {th:.1f} s)')
    de = abs(mc._grad_ecorr - (mc.e_corr + mc.e_t))
    report(f'{label}: E_corr + E(T) from the densities', de < 1e-10,
           f'{de:.1e}')


lambda_t('water+Ne, exact SCF, frozen 1s', WATER_NE, None, 1)
lambda_t('water+Ne, DF-SCF, all electrons', WATER_NE, 'cc-pvdz-jkfit', 0)

# ------------------------------------------------------------------ 3
print('3. CCSD(T) gradient against finite differences (4e-3/2e-3 Bohr)')


def fd_check(label, atoms, basis, jk, frozen, comps=None, charge=0):
    mol = gto.M(atom=atoms, basis=basis, charge=charge, verbose=0)
    if frozen == -1:
        frozen = chemcore(mol)
    mf = host_rhf(mol, jk)
    t = time.perf_counter()
    mc = gpu_cc(mf, frozen)
    tc = time.perf_counter() - t
    gr = mc.Gradients(ccsd_t=True)
    gr.z_tol = 1e-10
    t = time.perf_counter()
    g = gr.kernel()
    tg = time.perf_counter() - t
    gs = mf.to_gpu().nuc_grad_method().kernel()
    dm0 = mf.make_rdm1()
    if comps is None:
        comps = [(A, x) for A in range(mol.natm) for x in range(3)]
    err = errc = errs = 0.
    for A, x in comps:
        fs, fh = [], []
        for h in (4e-3, 2e-3):
            es, eh = [], []
            for s in (1, -1):
                at = [[a, list(r)] for a, r in atoms]
                at[A][1][x] += s * h * BOHR
                m = gto.M(atom=at, basis=basis, charge=charge, verbose=0)
                mfx = host_rhf(m, jk, dm0)
                mcx = gpu_cc(mfx, frozen)
                es.append(mcx.e_tot + mcx.ccsd_t())
                eh.append(mfx.e_tot)
            fs.append((es[0] - es[1]) / (2 * h))
            fh.append((eh[0] - eh[1]) / (2 * h))
        fd, fdh = (4 * fs[1] - fs[0]) / 3, (4 * fh[1] - fh[0]) / 3
        err = max(err, abs(g[A, x] - fd))
        errs = max(errs, abs(gs[A, x] - fdh))
        errc = max(errc, abs((g[A, x] - gs[A, x]) - (fd - fdh)))
    report(f'{label}: correlation gradient vs FD ({len(comps)} comps)',
           errc < TOL_G, f'{errc:.1e} (CCSD {tc:.1f} s, (T) gradient '
           f'{tg:.1f} s)')
    report(f'{label}: total gradient vs FD', err < 5 * TOL_G,
           f'{err:.1e} (SCF gradient floor {errs:.1e})')
    s = abs(g.sum(axis=0)).max()
    report(f'{label}: translational invariance', s < 1e-8, f'{s:.1e}')


fd_check('water cc-pVDZ, exact SCF, all electrons', WATER, 'cc-pvdz',
         None, 0)
fd_check('water cc-pVDZ, DF-SCF, frozen 1s(O)', WATER, 'cc-pvdz',
         'cc-pvdz-jkfit', 1)
fd_check('[CuCl2]- def2-SVP, DF-SCF, frozen core', CUCL2, 'def2-svp',
         'def2-universal-jkfit', -1, charge=-1)
if not QUICK:
    znaq = distorted(hexaaqua(), amp=0.03)
    fd_check('[Zn(H2O)6]2+ def2-SVP, DF-SCF, frozen core', znaq,
             'def2-svp', 'def2-universal-jkfit', -1,
             comps=[(0, 0), (1, 2), (3, 1)], charge=2)

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails
                                       else ''))
sys.exit(1 if fails else 0)
