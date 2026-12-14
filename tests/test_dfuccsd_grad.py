"""Density-fitted open-shell CCSD Λ and analytic nuclear gradients on the
GPU (``electrolites.dfuccsd_grad``; roadmap M2 correlation track item 8,
plan row E04, UCC part).

PySCF has a CPU DF-UCCSD energy and Λ (``pyscf.cc.dfuccsd``,
``pyscf.cc.uccsd_lambda``) and dense UCCSD densities
(``pyscf.cc.uccsd_rdm``), but no DF-UCCSD gradient. The checks:

1. **Λ against PySCF.** l1, l2 of the GPU solver against
   ``uccsd_lambda.kernel`` in the same orbitals with the same RI basis:
   NH2 (cc-pVDZ, exact UHF, frozen 1s), CH2 triplet (cc-pVDZ, DF-UHF, all
   electrons) and FeCl4- (S = 5/2, def2-SVP, DF-UHF, frozen core). On
   NH2 and FeCl4- Λ is solved again on the large-system path, which
   contracts PySCF's W_vvvo with l2 term by term instead of storing it.
2. **Densities.** The response 1-RDMs and the blocked three-index 2-RDM
   g^P_s = sum_{s'} Gamma^{s s'} c^P_{s'} against PySCF's dense
   ``_make_rdm1``/``_make_rdm2`` contracted with the same c (NH2, CH2);
   E_corr rebuilt from the densities (every gradient case).
3. **Gradient against finite differences.** Richardson central
   differences (4e-3/2e-3 Bohr) of the GPU DF-UCCSD energy; the displaced
   UHFs run on the host to an orbital-gradient norm of 1e-12. The
   correlation part (the gradient minus GPU4PySCF's UHF gradient, against
   FD of E_corr) is held to 1e-8. Cases: NH2 (cc-pVDZ, exact UHF, all electrons, all
   components); CH2 triplet (cc-pVDZ, DF-UHF, frozen 1s); FeCl4-
   (def2-SVP, DF-UHF, frozen core). Full mode adds [Fe(H2O)6]3+ (S = 5/2,
   def2-SVP, DF-UHF, frozen core, three components): the second size
   and second metal complex. Translational invariance is checked too.
4. **Closed-shell limit.** On a closed-shell UHF the DF-UCCSD gradient
   equals the restricted ``DFCCSD`` one (item 5).
5. **Refusals.** ROHF references; frozen virtual orbitals.

    python tests/test_dfuccsd_grad.py [quick]   # quick: no [Fe(H2O)6]3+
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, df
from pyscf import scf as hscf
from pyscf.cc import dfuccsd as hdfuccsd
from pyscf.cc import uccsd_lambda, uccsd_rdm
from pyscf.data.elements import chemcore

from electrolites import dfuccsd_grad
from electrolites.dfuccsd import DFUCCSD
from electrolites.eom_gpu import _on_pool

fails = []
QUICK = 'quick' in sys.argv[1:]
MOLS = 'benchmarks/molecules/'
TOL_G = 1e-8
BOHR = 0.52917721092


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


def host_uhf(mol, jk=None, dm0=None):
    """PySCF UHF to an orbital-gradient norm of 1e-12 (Newton where DIIS
    stalls): E_corr is linear in the orbital error, and its FD divides
    that error by 2h = 4e-3 Bohr."""
    def gmax(m):
        return abs(m.get_grad(m.mo_coeff, m.mo_occ)).max()
    mf = hscf.UHF(mol)
    if jk:
        mf = mf.density_fit(auxbasis=jk)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-12, 400
    mf.kernel(dm0=dm0)
    if gmax(mf) > 1e-12:
        mf = mf.newton()
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-12
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    g = gmax(mf)
    assert g < 1e-11, f'host UHF not converged (max |g| {g:.1e})'
    return mf


def gpu_cc(mf, frozen):
    mc = DFUCCSD(mf.to_gpu(), frozen=frozen or None)
    mc.conv_tol, mc.conv_tol_normt = 1e-13, 1e-11
    mc.max_cycle = 300
    mc.verbose = 0
    mc.kernel()
    assert mc.converged
    return mc


def host_ref(mf, mc, frozen):
    r = hdfuccsd.UCCSD(mf, frozen=frozen or None, mo_coeff=mc.mo_coeff,
                       mo_occ=mc.mo_occ)
    r.with_df = df.DF(mf.mol, auxbasis=df.make_auxbasis(mf.mol,
                                                        mp2fit=True))
    r.verbose = 0
    return r


def setup(atoms, basis, spin, charge=0, jk=None, frozen=0):
    mol = gto.M(atom=atoms, basis=basis, spin=spin, charge=charge,
                verbose=0)
    if frozen == -1:
        frozen = chemcore(mol)
    mf = host_uhf(mol, jk)
    return mol, mf, frozen


# ------------------------------------------------------------------ 1, 2
print('1. Λ against PySCF uccsd_lambda; 2. densities against the dense '
      'RDMs')


def lambda_check(label, atoms, basis, spin, charge=0, jk=None, frozen=0,
                 densities=False, direct=False):
    mol, mf, frozen = setup(atoms, basis, spin, charge, jk, frozen)
    mc = gpu_cc(mf, frozen)
    t = time.perf_counter()
    mc.solve_lambda()
    tg = time.perf_counter() - t
    r = host_ref(mf, mc, frozen)
    eris = r.ao2mo()
    t = time.perf_counter()
    conv, l1h, l2h = uccsd_lambda.kernel(r, eris, mc.t1, mc.t2,
                                         max_cycle=300, tol=1e-11,
                                         verbose=0)
    th = time.perf_counter() - t
    d = max(abs(x - y).max() for x, y in zip(mc.l1 + mc.l2, l1h + l2h))
    report(f'{label}: l1, l2', d < 1e-9 and mc.converged_lambda and conv,
           f'{d:.1e} ({dfuccsd_grad.STATS.get("lambda_cycles")} cycles; '
           f'GPU {tg:.1f} s, host {th:.1f} s)')
    if direct:
        # the large-system path: W_vvvo contracted with l2 term by term
        mc._lambda_direct = True
        mc.l1 = mc.l2 = None
        t = time.perf_counter()
        mc.solve_lambda()
        tg = time.perf_counter() - t
        mc._lambda_direct = None
        d = max(abs(x - y).max() for x, y in zip(mc.l1 + mc.l2,
                                                l1h + l2h))
        report(f'{label}: l1, l2 without W_vvvo',
               d < 1e-9 and mc.converged_lambda
               and dfuccsd_grad.STATS.get('lambda_direct_w'),
               f'{d:.1e} (GPU {tg:.1f} s)')
    if not densities:
        return

    def dens():
        ints = mc._build_ints()
        Ca = mc._active()
        cf = [ints.ri.fit(ints.ri.raw(Ca[s], Ca[s]))[1] for s in (0, 1)]
        amps = [tuple(cp.asarray(x) for x in y)
                for y in (mc.t1, mc.t2, mc.l1, mc.l2)]
        g = dfuccsd_grad.gamma_P(*amps, cf)
        gm = dfuccsd_grad.gamma1(*amps)
        return ([cp.asnumpy(x) for x in g], [cp.asnumpy(x) for x in gm],
                [cp.asnumpy(x) for x in cf])
    g, gm, cf = _on_pool(dens)()
    d1 = uccsd_rdm._gamma1_intermediates(r, mc.t1, mc.t2, mc.l1, mc.l2)
    dm1 = uccsd_rdm._make_rdm1(r, d1, with_frozen=False, with_mf=False)
    d = max(abs(gm[s] - dm1[s]).max() for s in (0, 1))
    report(f'{label}: response 1-RDMs', d < 1e-12, f'{d:.1e}')
    d2 = uccsd_rdm._gamma2_intermediates(r, mc.t1, mc.t2, mc.l1, mc.l2)
    aa, ab, bb = uccsd_rdm._make_rdm2(r, None, d2, with_dm1=False,
                                      with_frozen=False)
    ga = (np.einsum('pqrs,rsP->pqP', aa, cf[0])
          + np.einsum('pqrs,rsP->pqP', ab, cf[1]))
    gb = (np.einsum('pqrs,rsP->pqP', bb, cf[1])
          + np.einsum('pqrs,pqP->rsP', ab, cf[0]))
    ref = [.5 * (x + x.transpose(1, 0, 2)) for x in (ga, gb)]
    d = max(abs(g[s] - ref[s]).max() for s in (0, 1))
    report(f'{label}: blocked g^P vs dense 2-RDM', d < 1e-11, f'{d:.1e}')


lambda_check('NH2 cc-pVDZ, exact UHF, frozen 1s', NH2, 'cc-pvdz', 1,
             frozen=1, densities=True, direct=True)
lambda_check('CH2 cc-pVDZ, DF-UHF, all electrons', CH2, 'cc-pvdz', 2,
             jk='cc-pvdz-jkfit', densities=True)
lambda_check('FeCl4- def2-SVP, DF-UHF, frozen core', FECL4, 'def2-svp', 5,
             charge=-1, jk='def2-universal-jkfit', frozen=-1, direct=True)

# ------------------------------------------------------------------ 3
print('3. Gradient against finite differences (4e-3/2e-3 Bohr)')


def fd_check(label, atoms, basis, spin, charge=0, jk=None, frozen=0,
             comps=None):
    mol, mf, frozen = setup(atoms, basis, spin, charge, jk, frozen)
    t = time.perf_counter()
    mc = gpu_cc(mf, frozen)
    tc = time.perf_counter() - t
    gr = mc.Gradients()
    gr.z_tol = 1e-10
    t = time.perf_counter()
    g = gr.kernel()
    tg = time.perf_counter() - t
    de = abs(mc._grad_ecorr - mc.e_corr)
    report(f'{label}: E_corr from the response densities', de < 1e-10,
           f'{de:.1e}')
    gs = mf.to_gpu().nuc_grad_method().kernel()
    dm0 = mf.make_rdm1()
    if comps is None:
        comps = [(A, x) for A in range(mol.natm) for x in range(3)]
    # FD of E_corr itself: the CC's e_tot adds its own E_HF, recomputed on
    # the device, whose rounding (spread `dhf` below) FD would amplify
    err = errc = errs = 0.
    dhf = []
    for A, x in comps:
        fs, fh = [], []
        for h in (4e-3, 2e-3):
            es, eh = [], []
            for s in (1, -1):
                at = [[a, list(r)] for a, r in atoms]
                at[A][1][x] += s * h * BOHR
                m = gto.M(atom=at, basis=basis, spin=spin, charge=charge,
                          verbose=0)
                mfx = host_uhf(m, jk, dm0)
                cx = gpu_cc(mfx, frozen)
                es.append(cx.e_corr)
                eh.append(mfx.e_tot)
                dhf.append(cx.e_hf - mfx.e_tot)
            fs.append((es[0] - es[1]) / (2 * h))
            fh.append((eh[0] - eh[1]) / (2 * h))
        fd, fdh = (4 * fs[1] - fs[0]) / 3, (4 * fh[1] - fh[0]) / 3
        err = max(err, abs(g[A, x] - fd - fdh))
        errs = max(errs, abs(gs[A, x] - fdh))
        errc = max(errc, abs((g[A, x] - gs[A, x]) - fd))
    report(f'{label}: correlation gradient vs FD ({len(comps)} comps)',
           errc < TOL_G, f'{errc:.1e} (CCSD {tc:.1f} s, Λ+gradient '
           f'{tg:.1f} s)')
    report(f'{label}: total gradient vs FD', err < 5 * TOL_G,
           f'{err:.1e} (SCF gradient floor {errs:.1e}; device-host E_HF '
           f'spread {max(dhf) - min(dhf):.1e})')
    s = abs(g.sum(axis=0)).max()
    report(f'{label}: translational invariance', s < 1e-8, f'{s:.1e}')


fd_check('NH2 cc-pVDZ, exact UHF, all electrons', NH2, 'cc-pvdz', 1)
fd_check('CH2 cc-pVDZ, DF-UHF, frozen 1s', CH2, 'cc-pvdz', 2,
         jk='cc-pvdz-jkfit', frozen=1)
fd_check('FeCl4- def2-SVP, DF-UHF, frozen core', FECL4, 'def2-svp', 5,
         charge=-1, jk='def2-universal-jkfit', frozen=-1,
         comps=[(0, 0), (1, 1), (3, 2)])
if not QUICK:
    fd_check('[Fe(H2O)6]3+ def2-SVP, DF-UHF, frozen core', FEAQ, 'def2-svp',
             5, charge=3, jk='def2-universal-jkfit', frozen=-1,
             comps=[(0, 0), (1, 2), (3, 1)])

# ------------------------------------------------------------------ 4
print('4. Closed-shell limit against the restricted DFCCSD gradient')
from electrolites.dfccsd import DFCCSD                    # noqa: E402
mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
mrh = hscf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
mrh.conv_tol, mrh.conv_tol_grad = 1e-12, 1e-10
mrh.kernel()
mr = DFCCSD(mrh.to_gpu(), frozen=1)
mr.conv_tol, mr.conv_tol_normt, mr.max_cycle, mr.verbose = 1e-13, 1e-11, \
    300, 0
mr.kernel()
grr = mr.Gradients()
grr.z_tol = 1e-10
g_r = grr.kernel()
mu = DFUCCSD(hscf.addons.convert_to_uhf(mrh).to_gpu(), frozen=1)
mu.conv_tol, mu.conv_tol_normt, mu.max_cycle, mu.verbose = 1e-13, 1e-11, \
    300, 0
mu.kernel()
gru = mu.Gradients()
gru.z_tol = 1e-10
g_u = gru.kernel()
d = abs(g_u - g_r).max()
report('water cc-pVDZ DF-SCF fc: UCCSD vs RCCSD gradient', d < 1e-9,
       f'{d:.1e}')

# ------------------------------------------------------------------ 5
print('5. Refusals')
mol = gto.M(atom=NH2, basis='sto-3g', spin=1, verbose=0)
mrohf = hscf.ROHF(mol)
mrohf.kernel()
mc = DFUCCSD(mrohf.to_gpu())
mc.verbose = 0
mc.kernel()
try:
    mc.Gradients().kernel()
    report('ROHF reference refused', False)
except NotImplementedError:
    report('ROHF reference refused', True)
mf = host_uhf(mol)
mc = DFUCCSD(mf.to_gpu(), frozen=[[0, 6], [0, 6]])
mc.verbose = 0
mc.kernel()
try:
    mc.Gradients().kernel()
    report('frozen virtuals refused', False)
except NotImplementedError:
    report('frozen virtuals refused', True)

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails
                                       else ''))
sys.exit(1 if fails else 0)
