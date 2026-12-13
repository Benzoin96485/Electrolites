"""DF-UMP2 relaxed density and nuclear gradient on a UHF reference
(``electrolites.dfmp2_grad``, roadmap M2 correlation track, item 1).

Oracles:
- **Gradient.** PySCF has no DF-UMP2 gradient. The oracle is a central
  finite difference, Richardson-extrapolated over steps of 4e-3 and 2e-3
  Bohr, of the GPU4PySCF ``DFUMP2`` total energy. The correlation part,
  g - g_SCF, is checked separately against the FD of E_corr (see
  ``fd_check``).
  - The MP2 energy is not variational: an orbital gradient g moves it by
    about |L| g.
  - Every SCF is therefore converged on the host (PySCF) to max |g| < 1e-11
    and moved to the device. The GPU UHF stops at about 4e-10, which
    shows up as ~1e-8 Eh/Bohr of finite-difference noise.
- **Relaxed density.** Compared with PySCF ``dfump2_native`` on the host,
  from the same orbitals. Its Z-vector is solved by a tight host CG over
  PySCF's own ``fock_response_uhf`` (residual < 1e-13); PySCF's krylov
  CPHF leaves a floor near 1e-7.
  - Not on OH. Its 2Pi state has an exact zero mode of the orbital Hessian
    (the open pi_x <-> pi_y rotation), so the null-space part of the
    Z-vector depends on the solver. The gradient is unaffected.
- **Closed-shell limit.** A UHF on a closed-shell molecule must reproduce
  the restricted DF-MP2 gradient and density.

Cases:
- OH, NH2 and triplet CH2, organic radicals (SCS on CH2);
- FeCl4-, S = 5/2;
- [Fe(H2O)6]3+, S = 5/2, 19 atoms.

    python tests/test_dfump2_grad.py [quick]
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto
from pyscf import scf as hscf
from pyscf.mp import dfump2_native
from pyscf.data.elements import chemcore
from gpu4pyscf.mp import dfmp2, dfump2

from electrolites import dfmp2_grad

fails = []
QUICK = 'quick' in sys.argv[1:]
MOLS = 'benchmarks/molecules/'


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:58s} {detail}', flush=True)


def distorted(path_or_atoms, amp=0.05, seed=7):
    """atoms (Angstrom) from an xyz file or a list, every coordinate moved
    by a seeded uniform amount in [-amp, amp] so that no gradient component
    vanishes by symmetry."""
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


OH = distorted([['O', [0., 0., 0.]], ['H', [0., 0., 0.97]]])
NH2 = distorted([['N', [0., 0., 0.]], ['H', [0., 0.80, 0.62]],
                 ['H', [0., -0.80, 0.62]]])
CH2 = distorted([['C', [0., 0., 0.]], ['H', [0., 0.99, 0.62]],
                 ['H', [0., -0.99, 0.62]]])
WATER = distorted([['O', [0., 0., 0.117]], ['H', [0., 0.757, -0.467]],
                   ['H', [0., -0.757, -0.467]]])
FECL4 = distorted(MOLS + 'tmc_fecl4.xyz')
FEAQ = distorted(hexaaqua(), amp=0.03)


def scf_run(mol, unrestricted=True, jkfit=None, dm0=None):
    """host SCF to max |g| < 1e-11; returns (host, device) objects"""
    mf = (hscf.UHF if unrestricted else hscf.RHF)(mol)
    if jkfit:
        mf = mf.density_fit(auxbasis=jkfit)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 300
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError(f'host SCF not converged ({mol.atom[:1]}...)')
    return mf, mf.to_gpu()


def make_mp(mf, auxbasis, frozen, scs):
    # frozen = -1: PySCF's chemical core (chemcore)
    if frozen == -1:
        frozen = chemcore(mf.mol)
    cls = dfump2.DFUMP2 if mf.istype('UHF') else dfmp2.DFMP2
    mp = cls(mf, auxbasis=auxbasis, frozen=frozen or None)
    if scs is not None:
        mp.ps, mp.pt = scs
    return mp


def energy(mp):
    mp.kernel()
    ps, pt = getattr(mp, 'ps', 1.), getattr(mp, 'pt', 1.)
    return float(mp._scf.e_tot) + ps * float(mp.e_corr_os) + \
        pt * float(mp.e_corr_ss)


def mol_of(atoms, basis, charge=0, spin=0):
    return gto.M(atom=atoms, basis=basis, charge=charge, spin=spin,
                 verbose=0)


def fd_check(label, atoms, basis, auxbasis, jkfit, frozen, comps, charge=0,
             spin=0, scs=None, tol=2e-9):
    """Three numbers over the same displaced energies:

    - corr: (g_MP2 - g_SCF) against the FD of E_corr = E_MP2 - E_SCF, which
      is about 1 Eh and carries little round-off;
    - total: g_MP2 against the FD of E_MP2;
    - floor: GPU4PySCF's own analytic SCF gradient against the FD of E_SCF.
      Round-off in a ~1e3 Eh total energy (~1e-11 Eh) limits this to a few
      1e-9 Eh/Bohr for the iron complexes.

    Pass when corr < tol and total < max(tol, 1.5 floor)."""
    mol = mol_of(atoms, basis, charge, spin)
    mfh, mf = scf_run(mol, jkfit=jkfit)
    dm_ref = mfh.make_rdm1()
    mp = make_mp(mf, auxbasis, frozen, scs)
    e0 = energy(mp)
    t = time.perf_counter()
    g = dfmp2_grad.Gradients(mp)
    g.z_tol = 1e-10
    an = g.kernel()
    tg = time.perf_counter() - t
    g_scf = cp.asnumpy(mf.nuc_grad_method().kernel())
    w_tot = w_corr = w_scf = 0.
    unit = 1 / 0.52917721092              # Angstrom -> Bohr for the steps
    for A, x in comps:
        f = []
        for h in (4e-3, 2e-3):
            es = []
            for sgn in (1, -1):
                at = [[s, list(c)] for s, c in atoms]
                at[A][1][x] += sgn * h / unit
                m = mol_of(at, basis, charge, spin)
                mfd = scf_run(m, jkfit=jkfit, dm0=dm_ref)[1]
                et = energy(make_mp(mfd, auxbasis, frozen, scs))
                es.append(np.array([et, et - float(mfd.e_tot),
                                    float(mfd.e_tot)]))
            f.append((es[0] - es[1]) / (2 * h))
        fd = (4 * f[1] - f[0]) / 3
        w_tot = max(w_tot, abs(an[A, x] - fd[0]))
        w_corr = max(w_corr, abs(an[A, x] - g_scf[A, x] - fd[1]))
        w_scf = max(w_scf, abs(g_scf[A, x] - fd[2]))
    ok = w_corr < tol and w_tot < max(tol, 1.5 * w_scf)
    report(label, ok,
           f'corr {w_corr:.1e}, total {w_tot:.1e} (SCF floor {w_scf:.1e}) '
           f'Eh/Bohr, {len(comps)} comps, max |g| {abs(an).max():.3f}, '
           f'gradient {tg:.1f} s')
    return an


def tight_cphf(mf, Lvo, max_cycle, tol, logger):
    """drop-in for ``dfump2_native.solve_cphf_uhf``: (e_a - e_i) z + R[z]
    = -Lvo by Jacobi-preconditioned CG to a 1e-14 relative residual"""
    from scipy.sparse.linalg import LinearOperator, cg
    occ, e = mf.mo_occ, mf.mo_energy
    shp = [x.shape for x in Lvo]
    na = Lvo[0].size
    d = np.concatenate([(e[s][occ[s] == 0][:, None]
                         - e[s][occ[s] > 0][None, :]).ravel()
                        for s in (0, 1)])

    def mv(x):
        r = dfump2_native.fock_response_uhf(
            mf, [x[:na].reshape(shp[0]), x[na:].reshape(shp[1])],
            full=False)
        return d * x + np.concatenate([r[0].ravel(), r[1].ravel()])
    n = d.size
    A = LinearOperator((n, n), matvec=mv, dtype=float)
    M = LinearOperator((n, n), matvec=lambda x: x / d, dtype=float)
    b = -np.concatenate([Lvo[0].ravel(), Lvo[1].ravel()])
    try:
        z, info = cg(A, b, rtol=1e-14, atol=0, maxiter=500, M=M)
    except TypeError:                                  # scipy < 1.12
        z, info = cg(A, b, tol=1e-14, atol=0, maxiter=500, M=M)
    res = np.linalg.norm(mv(z) - b) / np.linalg.norm(b)
    tight_cphf.residual = res
    return [z[:na].reshape(shp[0]), z[na:].reshape(shp[1])]


dfump2_native.solve_cphf_uhf = tight_cphf


# ------------------------------------------------------------------ 1
print('1. closed-shell limit: UHF reference == RHF reference')
for jk, frozen in ((None, 0), ('cc-pvdz-jkfit', 1)):
    mol = mol_of(WATER, 'cc-pvdz')
    mfr = scf_run(mol, False, jk)[1]
    mfu = scf_run(mol, True, jk)[1]
    mpr = make_mp(mfr, 'cc-pvdz-ri', frozen, None)
    mpu = make_mp(mfu, 'cc-pvdz-ri', frozen, None)
    mpr.kernel()
    mpu.kernel()
    gr = dfmp2_grad.Gradients(mpr)
    gu = dfmp2_grad.Gradients(mpu)
    gr.z_tol = gu.z_tol = 1e-9
    d = abs(gr.kernel() - gu.kernel()).max()
    rr = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(mpr, True, 1e-9))
    ru = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(mpu, True, 1e-9))
    dd = abs(ru[0] + ru[1] - rr).max()
    tag = f'water cc-pVDZ, {"DF" if jk else "exact"} SCF, frozen={frozen}'
    report(f'{tag}: gradient, relaxed density', d < 1e-9 and dd < 1e-8,
           f'dG {d:.1e}, dP {dd:.1e} (E_SCF diff '
           f'{abs(mfr.e_tot - mfu.e_tot):.1e})')

# ------------------------------------------------------------------ 2
print('2. E2 and relaxed densities against PySCF dfump2_native (host)')
CASES = [('NH2', NH2, 'cc-pvdz', 'cc-pvdz-ri', None, 0, 1, 0, None),
         ('NH2 frozen core', NH2, 'cc-pvdz', 'cc-pvdz-ri', None, 0, 1, -1,
          None),
         ('triplet CH2, DF-UHF, SCS', CH2, 'def2-svp', 'def2-svp-ri',
          'def2-universal-jkfit', 0, 2, 0, (1.2, 1 / 3)),
         ('FeCl4- (S=5/2), DF-UHF', FECL4, 'def2-svp', 'def2-svp-ri',
          'def2-universal-jkfit', -1, 5, 0, None),
         ('FeCl4- (S=5/2), DF-UHF, frozen core', FECL4, 'def2-svp',
          'def2-svp-ri', 'def2-universal-jkfit', -1, 5, -1, None)]
if QUICK:
    CASES = CASES[:3]
for label, atoms, basis, aux, jk, charge, spin, frozen, scs in CASES:
    mol = mol_of(atoms, basis, charge, spin)
    mfh, mf = scf_run(mol, jkfit=jk)
    mp = make_mp(mf, aux, frozen, scs)
    mp.kernel()
    t = time.perf_counter()
    e2 = dfmp2_grad.grad_elec_uhf(mp, 1e-10, with_grad=False)[2]
    got = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(mp, True, 1e-10))
    tg = time.perf_counter() - t
    ps, pt = scs or (1., 1.)
    de = abs(e2 - ps * float(mp.e_corr_os) - pt * float(mp.e_corr_ss))
    t = time.perf_counter()
    ref = dfump2_native.DFUMP2(mfh, frozen=mp.frozen, auxbasis=aux)
    ref.ps, ref.pt = ps, pt
    ref.verbose = 0
    ref.kernel()
    pr = ref.make_rdm1(relaxed=True, ao_repr=True)
    tc = time.perf_counter() - t
    dec = abs(e2 - ref.e_corr)
    err = abs(got - pr).max()
    report(f'{label}: E2 vs GPU4PySCF and PySCF', de < 1e-10 and dec < 1e-9,
           f'{de:.1e} / {dec:.1e} (E2 {e2:.10f})')
    report(f'{label}: relaxed rdm1 (alpha, beta) vs PySCF', err < 1e-8,
           f'{err:.1e} (ref CPHF residual {tight_cphf.residual:.0e}; '
           f'GPU {tg:.1f} s for two, host {tc:.1f} s)')
    S = mol.intor('int1e_ovlp')
    na, nb = (np.einsum('ij,ji', got[s], S) for s in (0, 1))
    report(f'{label}: tr(P S) = N_alpha, N_beta',
           abs(na - mol.nelec[0]) < 1e-10 and abs(nb - mol.nelec[1]) < 1e-10,
           f'{na - mol.nelec[0]:.1e}, {nb - mol.nelec[1]:.1e}')

# ------------------------------------------------------------------ 3
print('3. gradient against finite differences')
all3 = lambda n: [(A, x) for A in range(n) for x in range(3)]   # noqa: E731
fd_check('OH cc-pVDZ, exact UHF, all 6 components', OH, 'cc-pvdz',
         'cc-pvdz-ri', None, 0, all3(2), spin=1)
fd_check('OH cc-pVDZ, DF-UHF, frozen core, all 6', OH, 'cc-pvdz',
         'cc-pvdz-ri', 'cc-pvdz-jkfit', -1, all3(2), spin=1)
fd_check('triplet CH2 def2-SVP, DF-UHF, SCS (6/5, 1/3), all 9', CH2,
         'def2-svp', 'def2-svp-ri', 'def2-universal-jkfit', 0, all3(3),
         spin=2, scs=(1.2, 1 / 3))
if not QUICK:
    fd_check('FeCl4- def2-SVP, DF-UHF, frozen core, all 15', FECL4,
             'def2-svp', 'def2-svp-ri', 'def2-universal-jkfit', -1, all3(5),
             charge=-1, spin=5)
    fd_check('[Fe(H2O)6]3+ def2-SVP, DF-UHF, frozen core, 6 comps', FEAQ,
             'def2-svp', 'def2-svp-ri', 'def2-universal-jkfit', -1,
             [(0, 0), (0, 2), (1, 1), (2, 0), (9, 2), (18, 1)], charge=3,
             spin=5)

# ------------------------------------------------------------------ 4
print('4. the feature binding, and what it refuses')
import electrolites                                             # noqa: E402
from gpu4pyscf import dft, scf                                  # noqa: E402
electrolites.enable('dfmp2_grad')
mol = mol_of(OH, 'cc-pvdz', spin=1)
mf = scf_run(mol, jkfit='cc-pvdz-jkfit')[1]
mp = dfump2.DFUMP2(mf, auxbasis='cc-pvdz-ri')
mp.kernel()
g1 = dfmp2_grad.Gradients(mp).kernel()
g2 = mp.Gradients().kernel()
g3 = mp.nuc_grad_method().kernel()
report('DFUMP2.Gradients() / nuc_grad_method() == dfmp2_grad',
       max(abs(g1 - g2).max(), abs(g1 - g3).max()) < 1e-10,
       f'{max(abs(g1 - g2).max(), abs(g1 - g3).max()):.1e}')
# UKS with LDA/GGA/meta-GGA, global or range-separated hybrids is supported
# (tests/test_dhdft_uks.py, tests/test_dhdft_mgga_rsh.py); NLC is not
for name, mk in (('UKS NLC (wB97X-V)',
                  lambda: dft.UKS(mol, xc='wb97x-v').run()),
                 ('ROHF', lambda: scf.ROHF(mol).run())):
    try:
        m = mk()
        cls = dfump2.DFUMP2 if m.istype('UHF') else dfmp2.DFMP2
        cls(m).Gradients().kernel()
        report(f'{name} reference raises', False)
    except NotImplementedError as err:
        report(f'{name} reference raises', True, str(err)[:60])

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
