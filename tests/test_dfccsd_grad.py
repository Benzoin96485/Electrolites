"""Density-fitted closed-shell CCSD: energy, Λ, (T) and analytic nuclear
gradients on the GPU (``electrolites.dfccsd``, roadmap M2 correlation
track, item 5).

PySCF has a CPU DF-CCSD energy and Λ (``pyscf.cc.dfccsd``) but no DF-CCSD
gradient. The checks:

1. **Against PySCF's DF-CCSD.** E_corr, the amplitudes, λ and the (T)
   energy, with exact and density-fitted SCF, all-electron and frozen core,
   on the same RI basis. Λ is solved twice, once with the fitted MO
   (ac|bd) and once through the AO-direct ladder fed from the fitted
   integrals; both must agree.
2. **Blocked three-index density.** g^P = Gamma c^P built from the 2-RDM
   blocks without the nmo^4 2-RDM or its v^4 block, against the dense
   2-RDM contraction. The gradient is compared too.
3. **Gradient against finite differences.** Richardson central differences
   (4e-3/2e-3 Bohr) of the GPU DF-CCSD energy. The displaced SCFs run on
   the host to |g| < 1e-11 (DIIS; Newton to 1e-10 where DIIS stalls). The correlation part (the gradient minus
   GPU4PySCF's SCF gradient, against FD of E_corr) is held to 1e-8; the
   total is printed with the SCF gradient's own FD floor. Cases: water (cc-pVDZ; exact SCF, all
   electrons; DF-SCF, frozen core); closed-shell [CuCl2]- (def2-SVP,
   frozen core, DF-SCF); full mode adds [Zn(H2O)6]2+ (def2-SVP, frozen
   core, DF-SCF), the second size and second metal complex, on three
   components.
   The sum over atoms (translational invariance) is checked as well.
4. **Refusals.** UHF and KS references; frozen virtual orbitals.

    python tests/test_dfccsd_grad.py [quick]      # quick: no [Zn(H2O)6]2+
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, scf as hscf, df
from pyscf.cc import dfccsd as hdfccsd
from pyscf.data.elements import chemcore

import electrolites
electrolites.enable('ccsd_t')
from electrolites import dfccsd, eom_gpu
from electrolites.dfccsd import DFCCSD

fails = []
QUICK = 'quick' in sys.argv[1:]
MOLS = 'benchmarks/molecules/'
TOL_E = 1e-9
TOL_G = 1e-8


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
print('1. DF-CCSD energy, Λ and (T) against PySCF pyscf.cc.dfccsd')


def vs_pyscf(label, atoms, basis, jk, frozen, charge=0, ao_check=False):
    mol = gto.M(atom=atoms, basis=basis, charge=charge, verbose=0)
    if frozen == -1:
        frozen = chemcore(mol)
    mf = host_rhf(mol, jk)
    t = time.perf_counter()
    mc = gpu_cc(mf, frozen, tight=False)
    et = mc.ccsd_t()
    mc.solve_lambda()
    tg = time.perf_counter() - t
    mh = hdfccsd.RCCSD(mf, frozen=frozen or None)
    mh.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    mh.conv_tol, mh.conv_tol_normt, mh.max_cycle = 1e-12, 1e-10, 300
    t = time.perf_counter()
    mh.kernel()
    eth = mh.ccsd_t()
    mh.solve_lambda()
    th = time.perf_counter() - t
    de = abs(mc.e_corr - mh.e_corr)
    dt = max(abs(cp.asnumpy(mc.t1) - mh.t1).max(),
             abs(cp.asnumpy(mc.t2) - mh.t2).max())
    dl = max(abs(cp.asnumpy(mc.l1) - mh.l1).max(),
             abs(cp.asnumpy(mc.l2) - mh.l2).max())
    report(f'{label}: E_corr', de < TOL_E,
           f'{de:.1e} (E_corr {mc.e_corr:.10f}; GPU {tg:.1f} s, host '
           f'{th:.1f} s)')
    report(f'{label}: t1, t2 / l1, l2', dt < 1e-8 and dl < 1e-8,
           f'{dt:.1e} / {dl:.1e}')
    report(f'{label}: (T)', abs(et - eth) < TOL_E, f'{abs(et - eth):.1e}')
    if ao_check:
        l2 = mc.l2.copy()
        calls = []
        ladder = eom_gpu._ladder

        def counted(*a, **k):
            calls.append(1)
            return ladder(*a, **k)
        eom_gpu._ladder = counted
        try:
            mc._eom_ao_ladder, mc._eom_vvvv = True, None
            mc.l1 = mc.l2 = None
            mc.solve_lambda()
        finally:
            eom_gpu._ladder = ladder
            mc._eom_ao_ladder = False
        d = float(abs(mc.l2 - l2).max())
        report(f'{label}: Λ through the AO-direct ladder',
               d < 1e-9 and len(calls) > 0,
               f'{d:.1e} ({len(calls)} AO ladder calls)')


vs_pyscf('water+Ne cc-pVDZ, exact SCF, frozen 1s(O)', WATER_NE, 'cc-pvdz',
         None, 1, ao_check=True)
vs_pyscf('water+Ne cc-pVDZ, DF-SCF, all electrons', WATER_NE, 'cc-pvdz',
         'cc-pvdz-jkfit', 0)
vs_pyscf('[CuCl2]- def2-SVP, DF-SCF, frozen core', CUCL2, 'def2-svp',
         'def2-universal-jkfit', -1, charge=-1)

# ------------------------------------------------------------------ 2
print('2. Blocked three-index density against the dense 2-RDM')
mol = gto.M(atom=WATER_NE, basis='cc-pvdz', verbose=0)
mf = host_rhf(mol, None)
mc = gpu_cc(mf, 1, tight=False)
mc.solve_lambda()
from electrolites import ccsd_rdm_gpu                     # noqa: E402
t1, t2, l1, l2 = ccsd_rdm_gpu._amps(mc, None, None, None, None)
dfi = mc._build_df()
c = dfi.ri.fit(dfi.ri.raw(dfi.C, dfi.C))[1]
na, naux = dfi.nact, c.shape[-1]
g = dfccsd._gamma_P(mc, t1, t2, l1, l2, c)
Gam = dfccsd._densities(mc)[1]
gd = (Gam.reshape(na * na, -1) @ c.reshape(na * na, naux)).reshape(g.shape)
Gam = None
d = float(abs(g - gd).max())
report('g^P blocked vs dense (water+Ne, frozen 1s)', d < 1e-11, f'{d:.1e}')
mc._grad_dense = True
de0 = dfccsd.grad_elec(mc)[1]
mc._grad_dense = False
de1 = dfccsd.grad_elec(mc)[1]
d = abs(de0 - de1).max()
report('gradient blocked vs dense', d < 1e-11, f'{d:.1e}')
ec = mc._grad_ecorr
report('E_corr from the response densities', abs(ec - mc.e_corr) < 1e-9,
       f'{abs(ec - mc.e_corr):.1e}')

# ------------------------------------------------------------------ 3
print('3. Gradient against finite differences (4e-3/2e-3 Bohr)')
BOHR = 0.52917721092


def fd_check(label, atoms, basis, jk, frozen, comps=None, charge=0):
    mol = gto.M(atom=atoms, basis=basis, charge=charge, verbose=0)
    if frozen == -1:
        frozen = chemcore(mol)
    mf = host_rhf(mol, jk)
    t = time.perf_counter()
    mc = gpu_cc(mf, frozen)
    tc = time.perf_counter() - t
    gr = mc.Gradients()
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
                es.append(gpu_cc(mfx, frozen).e_tot)
                eh.append(mfx.e_tot)
            fs.append((es[0] - es[1]) / (2 * h))
            fh.append((eh[0] - eh[1]) / (2 * h))
        fd, fdh = (4 * fs[1] - fs[0]) / 3, (4 * fh[1] - fh[0]) / 3
        err = max(err, abs(g[A, x] - fd))
        errs = max(errs, abs(gs[A, x] - fdh))
        errc = max(errc, abs((g[A, x] - gs[A, x]) - (fd - fdh)))
    # the correlation part (gradient minus GPU4PySCF's SCF gradient against
    # FD of E_corr) is the test; the total also carries the SCF gradient's
    # own FD floor, which is printed
    report(f'{label}: correlation gradient vs FD ({len(comps)} comps)',
           errc < TOL_G, f'{errc:.1e} (CCSD {tc:.1f} s, Λ+gradient {tg:.1f} s)')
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
    # distorted ferrocene's RHF stalls at max |g| ~ 1e-8 (host and GPU,
    # DIIS and Newton), too loose for FD of a non-variational energy; the
    # closed-shell d10 Zn(II) aqua ion converges
    znaq = distorted(hexaaqua(), amp=0.03)
    fd_check('[Zn(H2O)6]2+ def2-SVP, DF-SCF, frozen core', znaq,
             'def2-svp', 'def2-universal-jkfit', -1,
             comps=[(0, 0), (1, 2), (3, 1)], charge=2)

# ------------------------------------------------------------------ 4
print('4. Refusals')
from gpu4pyscf import scf, dft                           # noqa: E402
mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
for name, mf in (('UHF', scf.UHF(mol)), ('RKS', dft.RKS(mol, xc='pbe'))):
    try:
        DFCCSD(mf)
        report(f'{name} reference refused', False)
    except NotImplementedError:
        report(f'{name} reference refused', True)
mf = host_rhf(mol, None)
mc = DFCCSD(mf.to_gpu(), frozen=[0, 6])
mc.kernel()
try:
    mc.Gradients().kernel()
    report('frozen virtuals refused', False)
except NotImplementedError:
    report('frozen virtuals refused', True)

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails
                                       else ''))
sys.exit(1 if fails else 0)
