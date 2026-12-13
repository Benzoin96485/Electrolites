"""High-spin ROHF-MP2 (RMP2) energy, relaxed density and nuclear gradient
(``electrolites.dfromp2``, roadmap M2 correlation track, item 3).

Neither PySCF nor GPU4PySCF has ROHF-MP2 gradients, and ORCA 6.1.1
refuses ROHF relaxed densities. The oracles:

1. **Energy, against ORCA 6.1.1.** The reference numbers were produced
   with:

       ! ROHF RI-MP2 def2-SVP def2-SVP/C NoCOSX VeryTightSCF NoFrozenCore
       %scf TolG 1e-9 TolE 1e-12 end

   on the distorted NH2 below. They cover all electrons, ``FrozenCore``
   and ``RI-SCS-MP2``. ORCA prints 9 decimals. The energy is also
   compared with an independent host recipe on a density-fitted ROHF:
   PySCF ROHF, semicanonicalisation and a DF-RMP2 in numpy.
2. **Closed-shell limit.** An ROHF on a closed shell must reproduce the
   restricted DF-MP2 gradient and relaxed density.
3. **Relaxed density, against finite fields.** tr((P_a + P_b) r) against
   dE/dF of the RMP2 energy. The GPU ROHF gets the field in its core
   Hamiltonian too, since the semicanonical Fock matrix and the singles
   depend on it. The FD is a Richardson tableau at 2e-3/1e-3 a.u.
4. **Gradient, against central finite differences.** Richardson over
   4e-3/2e-3 Bohr. Every SCF is a host PySCF ROHF converged to
   max |g| < 1e-10 (the reference from a UHF density) and moved to the
   device. Three numbers are reported:
   - the correlation part, g - g_ROHF against the FD of E_corr;
   - the total;
   - the floor of the GPU ROHF gradient against the FD of E_ROHF.

   GPU4PySCF has no ROHF gradient; ours is the UHF gradient of the
   semicanonical orbitals. It is also compared with PySCF's ROHF gradient.
5. **Bindings and refusals.**

Cases:
- NH2 and triplet CH2, organic radicals; SCS on CH2;
- [Fe(H2O)6]3+, S = 5/2, 19 atoms;
- FeCl4-, S = 5/2, energy only. Its ROHF stalls at max |g| 6e-10 to
  7e-9 in PySCF DIIS (with or without a level shift), PySCF Newton and
  GPU4PySCF, which is too loose for a finite-difference oracle of a
  non-variational energy.

    python tests/test_dfromp2_grad.py [quick]
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, df as hdf, lib
from pyscf import scf as hscf
from pyscf.data.elements import chemcore
from gpu4pyscf import scf as gscf
from gpu4pyscf.mp import dfmp2

from electrolites import dfmp2_grad
from electrolites.dfromp2 import DFROMP2

fails = []
QUICK = 'quick' in sys.argv[1:]
MOLS = 'benchmarks/molecules/'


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
SCS = (6 / 5, 1 / 3)


def mol_of(atoms, basis, charge=0, spin=0):
    return gto.M(atom=atoms, basis=basis, charge=charge, spin=spin,
                 verbose=0)


def host_rohf(mol, jk=None, dm0=None, h1=None, gtol=1e-10):
    """PySCF ROHF to max |g| < gtol (h1: a replacement core Hamiltonian),
    returned with its device copy. Without dm0 it starts from a converged
    UHF density. From the default guess, the FeCl4- ROHF lands in a state
    0.5 Eh too high, and GPU DIIS stalls on the Cu macrocycle."""
    def build(cls):
        m = cls(mol)
        if jk:
            m = m.density_fit(auxbasis=jk)
        if h1 is not None:
            m.get_hcore = lambda *a: h1
        return m
    if dm0 is None:
        u = build(hscf.UHF)
        u.conv_tol, u.max_cycle = 1e-9, 300
        u.kernel()
        dm0 = u.make_rdm1()
    mf = build(hscf.ROHF)
    # the orbital-gradient criterion binds; an energy criterion below
    # 1e-12 is round-off for the Fe complexes
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 300
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf = mf.newton()
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-11, 100
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    g = abs(mf.get_grad(mf.mo_coeff, mf.mo_occ)).max()
    if g > gtol:
        raise RuntimeError(f'host ROHF not converged (max |g| {g:.1e})')
    mfg = mf.to_gpu()
    if h1 is not None:
        h1g = cp.asarray(h1)
        mfg.get_hcore = lambda *a: h1g
    return mf, mfg


def romp(mfg, aux, frozen, scs=None):
    if frozen == -1:
        frozen = chemcore(mfg.mol)
    mp = DFROMP2(mfg, frozen=frozen or None, auxbasis=aux)
    if scs:
        mp.ps, mp.pt = scs
    mp.kernel()
    return mp


def host_rmp2(mf, aux, nfc, scs=(1., 1.)):
    """Independent host RMP2: PySCF ROHF orbitals, semicanonicalised per
    spin over all occupied / virtual orbitals, the lowest nfc frozen,
    singles over active occupied, DF doubles in numpy."""
    mol = mf.mol
    C = mf.mo_coeff
    nmo = C.shape[1]
    na, nb = mol.nelec
    dm = mf.make_rdm1()
    vj, vk = mf.get_jk(mol, np.asarray(dm))
    h = mf.get_hcore()
    Cs, eps = [], []
    for s, no in ((0, na), (1, nb)):
        fs = C.T @ (h + vj[0] + vj[1] - vk[s]) @ C
        u = np.zeros((nmo, nmo))
        e = np.zeros(nmo)
        for b0, b1 in ((0, no), (no, nmo)):
            e[b0:b1], u[b0:b1, b0:b1] = np.linalg.eigh(fs[b0:b1, b0:b1])
        Cs.append(C @ u)
        eps.append(e)
    e1 = 0.
    for s, no in ((0, na), (1, nb)):
        f = Cs[s].T @ (h + vj[0] + vj[1] - vk[s]) @ Cs[s]
        t = f[nfc:no, no:] / (eps[s][nfc:no, None] - eps[s][None, no:])
        e1 += float((t * f[nfc:no, no:]).sum())
    auxmol = hdf.addons.make_auxmol(mol, aux)
    L = np.linalg.cholesky(auxmol.intor('int2c2e'))
    j3 = hdf.incore.aux_e2(mol, auxmol, 'int3c2e')
    B = []
    for s, no in ((0, na), (1, nb)):
        b = lib.einsum('ijP,ia,jb->abP', j3, Cs[s][:, nfc:no], Cs[s][:, no:])
        nP = b.shape[2]
        B.append(np.linalg.solve(L, b.reshape(-1, nP).T).T.reshape(b.shape))
    nos = (na, nb)

    def den(s1, s2):
        return (eps[s1][nfc:nos[s1], None, None, None]
                - eps[s1][None, nos[s1]:, None, None]
                + eps[s2][None, None, nfc:nos[s2], None]
                - eps[s2][None, None, None, nos[s2]:])
    k = lib.einsum('iaP,jbP->iajb', B[0], B[1])
    eos = float((k * k / den(0, 1)).sum())
    ess = 0.
    for s in (0, 1):
        k = lib.einsum('iaP,jbP->iajb', B[s], B[s])
        ess += .5 * float(((k - k.transpose(0, 3, 2, 1)) * k / den(s, s)).sum())
    return e1 + scs[0] * eos + scs[1] * ess


def richardson(fs):
    for k in range(1, len(fs)):
        fs = [(4 ** k * fs[i + 1] - fs[i]) / (4 ** k - 1)
              for i in range(len(fs) - 1)]
    return fs[0]


# ------------------------------------------------------------------ 1
print('1. energy against ORCA 6.1.1 and a host recipe')
mol = mol_of(NH2, 'def2-svp', spin=1)
mfh, mfg = host_rohf(mol)
ORCA_E_ROHF = -55.51148795504504
for label, frozen, scs, ref, ref1 in (
        ('all electrons', 0, None, -0.149270451,
         (-0.001361923, -0.001357524)),
        ('frozen core', 1, None, -0.146623247,
         (-0.001348229, -0.001344093)),
        ('SCS (6/5, 1/3)', 0, SCS, -0.150474070,
         (-0.001361923, -0.001357524))):
    mp = romp(mfg, 'def2-svp-ri', frozen, scs)
    d = abs(mp.e_corr - ref)
    d1 = max(abs(a - b) for a, b in zip(mp.e_corr_singles, ref1))
    report(f'NH2 def2-SVP, exact ROHF, {label}: E_corr, singles',
           d < 2e-9 and d1 < 1e-9,
           f'{d:.1e}, {d1:.1e} (E_corr {mp.e_corr:.10f}; '
           f'E_ROHF vs ORCA {abs(mfg.e_tot - ORCA_E_ROHF):.1e})')
for label, atoms, basis, jk, aux, charge, spin, nfc, scs in (
        ('CH2 triplet def2-SVP, DF-ROHF, frozen core, SCS', CH2, 'def2-svp',
         'def2-universal-jkfit', 'def2-svp-ri', 0, 2, 1, SCS),
        ('FeCl4- (S=5/2) def2-SVP, DF-ROHF, frozen core', FECL4,
         'def2-svp', 'def2-universal-jkfit', 'def2-svp-ri', -1, 5, -1,
         None)):
    if QUICK and 'Fe' in label:
        continue
    mol = mol_of(atoms, basis, charge, spin)
    # both sides use the same orbitals; the FeCl4- ROHF stalls near 1e-8
    mfh, mfg = host_rohf(mol, jk, gtol=1e-7)
    n = chemcore(mol) if nfc == -1 else nfc
    mp = romp(mfg, aux, n, scs)
    ref = host_rmp2(mfh, aux, n, scs or (1., 1.))
    report(f'{label}: E_corr vs host recipe', abs(mp.e_corr - ref) < 1e-10,
           f'{abs(mp.e_corr - ref):.1e} (E_corr {mp.e_corr:.10f})')

# ------------------------------------------------------------------ 2
print('2. closed-shell limit: ROHF == RHF')
for jk, frozen in ((None, 0), ('cc-pvdz-jkfit', 1)):
    mol = mol_of(WATER, 'cc-pvdz')
    mfr = hscf.RHF(mol)
    if jk:
        mfr = mfr.density_fit(auxbasis=jk)
    mfr.conv_tol, mfr.conv_tol_grad, mfr.max_cycle = 1e-12, 1e-11, 300
    mfr.kernel()
    if not mfr.converged:
        mfr = mfr.newton()
        mfr.conv_tol, mfr.conv_tol_grad = 1e-12, 1e-11
        mfr.kernel(mfr.mo_coeff, mfr.mo_occ)
    assert mfr.converged
    mfrg = mfr.to_gpu()
    mpr = dfmp2.DFMP2(mfrg, frozen=frozen or None, auxbasis='cc-pvdz-ri')
    mpr.kernel()
    gr = dfmp2_grad.Gradients(mpr)
    gr.z_tol = 1e-10
    a = gr.kernel()
    pr = cp.asnumpy(dfmp2_grad.make_rdm1_relaxed(mpr, True, 1e-10))
    # an ROHF holding the RHF orbitals
    mfo = gscf.ROHF(mol)
    if jk:
        mfo = mfo.density_fit(auxbasis=jk)
    mfo.mo_coeff, mfo.mo_occ = mfrg.mo_coeff, mfrg.mo_occ
    mfo.mo_energy, mfo.e_tot, mfo.converged = (mfrg.mo_energy, mfrg.e_tot,
                                               True)
    mp = romp(mfo, 'cc-pvdz-ri', frozen)
    go = mp.Gradients()
    go.z_tol = 1e-10
    b = go.kernel()
    po = cp.asnumpy(mp.make_rdm1_relaxed(True, 1e-10))
    de = abs(mp.e_corr - float(mpr.e_corr))
    report(f'water cc-pVDZ, {"DF" if jk else "exact"} SCF, frozen={frozen}: '
           'E, gradient, density',
           de < 1e-11 and abs(a - b).max() < 1e-10
           and abs(po[0] + po[1] - pr).max() < 1e-10,
           f'dE {de:.1e}, dG {abs(a - b).max():.1e}, '
           f'dP {abs(po[0] + po[1] - pr).max():.1e}')

# ------------------------------------------------------------------ 3
print('3. relaxed density: tr(P r) against the finite-field dE/dF')
H2 = (2e-3, 1e-3)
FF = [('NH2 def2-SVP, exact ROHF, frozen core', NH2, 'def2-svp', None,
       'def2-svp-ri', 0, 1, 1, None, H2),
      ('CH2 triplet def2-SVP, DF-ROHF, frozen core, SCS', CH2, 'def2-svp',
       'def2-universal-jkfit', 'def2-svp-ri', 0, 2, 1, SCS, H2),
      ('[Fe(H2O)6]3+ (S=5/2) def2-SVP, DF-ROHF, frozen core', FEAQ,
       'def2-svp', 'def2-universal-jkfit', 'def2-svp-ri', 3, 5, -1, None,
       H2)]
if QUICK:
    FF = FF[:2]
for label, atoms, basis, jk, aux, charge, spin, frozen, scs, steps in FF:
    mol = mol_of(atoms, basis, charge, spin)
    mfh, mfg = host_rohf(mol, jk)
    mp = romp(mfg, aux, frozen, scs)
    t = time.perf_counter()
    P = cp.asnumpy(mp.make_rdm1_relaxed(True, 1e-10))
    tg = time.perf_counter() - t
    r = mol.intor('int1e_r')
    an = np.einsum('xij,ji->x', r, P[0] + P[1])
    dm0 = mfh.make_rdm1()
    hf = np.einsum('xij,ji->x', r, dm0[0] + dm0[1])
    h0 = mfh.get_hcore()
    fd = np.zeros((3, 3))
    for x in range(3):
        f = []
        for h in steps:
            es = []
            for sg in (1, -1):
                mh, mg = host_rohf(mol, jk, dm0=dm0,
                                   h1=h0 + sg * h * r[x])
                ec = romp(mg, aux, frozen, scs).e_corr
                es.append(np.array([ec, mh.e_tot + ec, mh.e_tot]))
            f.append((es[0] - es[1]) / (2 * h))
        fd[:, x] = richardson(f)
    w = np.max(abs(np.array([an - hf, an, hf]) - fd), axis=1)
    report(label, w[0] < 2e-9 and w[1] < max(2e-9, 1.5 * w[2]),
           f'corr {w[0]:.1e}, total {w[1]:.1e} (ROHF floor {w[2]:.1e}); '
           f'|relaxation| {abs(an - hf).max():.1e}; GPU density {tg:.1f} s')

# ------------------------------------------------------------------ 4
print('4. gradient against finite differences')


def fd_check(label, atoms, basis, jk, aux, frozen, comps, charge=0, spin=0,
             scs=None, tol=2e-9):
    mol = mol_of(atoms, basis, charge, spin)
    mfh, mfg = host_rohf(mol, jk)
    mp = romp(mfg, aux, frozen, scs)
    t = time.perf_counter()
    g = mp.Gradients()
    g.z_tol = 1e-10
    an = g.kernel()
    tg = time.perf_counter() - t
    nit = dfmp2_grad.STATS.get('z iterations')
    g_scf = cp.asnumpy(mp._umf.nuc_grad_method().kernel())
    d_scf = abs(g_scf - mfh.nuc_grad_method().kernel()).max()
    w = np.zeros(3)
    unit = 1 / 0.52917721092
    dm0 = mfh.make_rdm1()
    for A, x in comps:
        f = []
        for h in (4e-3, 2e-3):
            es = []
            for sg in (1, -1):
                at = [[s, list(c)] for s, c in atoms]
                at[A][1][x] += sg * h / unit
                mh, mg = host_rohf(mol_of(at, basis, charge, spin), jk,
                                   dm0=dm0)
                ec = romp(mg, aux, frozen, scs).e_corr
                es.append(np.array([ec, mh.e_tot + ec, mh.e_tot]))
            f.append((es[0] - es[1]) / (2 * h))
        fd = richardson(f)
        w = np.maximum(w, abs(np.array([an[A, x] - g_scf[A, x], an[A, x],
                                        g_scf[A, x]]) - fd))
    ok = w[0] < tol and w[1] < max(tol, 1.5 * w[2]) and d_scf < 1e-8
    report(label, ok,
           f'corr {w[0]:.1e}, total {w[1]:.1e} (ROHF floor {w[2]:.1e}; '
           f'vs PySCF ROHF grad {d_scf:.1e}), {len(comps)} comps, max |g| '
           f'{abs(an).max():.3f}, gradient {tg:.1f} s, {nit} z iterations')


all3 = lambda n: [(A, x) for A in range(n) for x in range(3)]   # noqa: E731
fd_check('NH2 def2-SVP, exact ROHF, frozen core, all 9', NH2, 'def2-svp',
         None, 'def2-svp-ri', 1, all3(3), spin=1)
fd_check('CH2 triplet def2-SVP, DF-ROHF, frozen core, SCS, all 9', CH2,
         'def2-svp', 'def2-universal-jkfit', 'def2-svp-ri', 1, all3(3),
         spin=2, scs=SCS)
if not QUICK:
    fd_check('[Fe(H2O)6]3+ def2-SVP, DF-ROHF, frozen core, 6 comps', FEAQ,
             'def2-svp', 'def2-universal-jkfit', 'def2-svp-ri', -1,
             [(0, 0), (0, 2), (1, 1), (2, 0), (9, 2), (18, 1)], charge=3,
             spin=5)

# ------------------------------------------------------------------ 5
print('5. bindings and refusals')
from gpu4pyscf import dft                                       # noqa: E402
mol = mol_of(NH2, 'cc-pvdz', spin=1)
mfg = host_rohf(mol, 'cc-pvdz-jkfit')[1]
mp = romp(mfg, 'cc-pvdz-ri', 0)
g1 = mp.Gradients().kernel()
g2 = mp.nuc_grad_method().kernel()
report('DFROMP2.Gradients() == nuc_grad_method()',
       abs(g1 - g2).max() < 1e-10, f'{abs(g1 - g2).max():.1e}')
for name, mk in (('ROKS reference', lambda: DFROMP2(dft.ROKS(mol))),
                 ('UHF reference', lambda: DFROMP2(mfg.to_cpu().to_uhf()
                                                   .to_gpu())),
                 ('frozen virtual', lambda: DFROMP2(
                     mfg, frozen=[0, mol.nao - 1]).Gradients().kernel())):
    try:
        mk()
        report(f'{name} raises', False)
    except (NotImplementedError, TypeError) as err:
        report(f'{name} raises', True, str(err)[:60])

# an unconverged ROHF: the residual is reported and warned about
import io                                                       # noqa: E402
mfu = gscf.ROHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
mfu.max_cycle, mfu.verbose = 2, 0
mfu.kernel()
mpu = romp(mfu, 'cc-pvdz-ri', 0)
mpu.stdout, mpu.verbose = io.StringIO(), 2
mpu.Gradients().kernel()
gres = dfmp2_grad.STATS['max |ROHF orbital gradient|']
report('unconverged ROHF: residual reported and warned',
       gres > 1e-5 and 'not converged' in mpu.stdout.getvalue(),
       f'max |orbital gradient| {gres:.1e}')

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
