"""Multistate CASPT2 / NEVPT2 (``electrolites.mrpt2_multistate``):

1. MS-, XMS-, XDW- (zeta 5 Eh^-2) and RMS-CASPT2, XMS-CASPT2 with the
   MS-MR contraction (also with a real shift and as CASPT2-D) and FIC
   QD-NEVPT2 effective Hamiltonians against the brute force in the full
   determinant space (MS-MR with the IPEA shift: one state against the
   single-state IPEA-CASPT2, there is no brute force of the IPEA shift)
   (``mrpt2_ref``: first-order wave functions as vectors, <I|H|Psi_J^(1)>
   by a full-space sigma; MS-MR: the union of all rotated states'
   functions) on a three-root CASCI(4,4) of CH4;
2. per-root single-state CASPT2 / FIC- / SC-NEVPT2 of a state-averaged
   CASSCF against ORCA 6.1.1 ('canonical for each state');
3. QD-NEVPT2 (SC, Van Vleck) against ORCA 6.1.1 (``PTMethod SC_NEVPT2,
   QDType QD_VanVleck``): CH2 singlets SA-3 CASSCF(4,4) at two
   geometries, near-square H4 SA-2 CASSCF(4,4) (off-diagonals 4e-3 Eh).
   ORCA prints the unsymmetrized diag(E) + B to 6 decimals;
4. the H class in blocks of virtuals (``h_class='blocks'``) on a
   distorted formaldehyde, three-root CASCI(4,4) (no symmetry, all
   couplings nonzero): same H_eff for MS/XMS-CASPT2 (also MS-MR, with an
   imaginary shift) and QD-NEVPT2.

ORCA 6.1.1 has no MS/XMS-CASPT2 for FIC_CASPT2 (``QDType`` is accepted
only with SC-NEVPT2), so those are checked against the brute force only.

    python tests/test_mrpt2_multistate.py
"""
import numpy as np
from pyscf import gto, scf, mcscf, fci

from electrolites import caspt2_gpu as C
from electrolites import fic_nevpt2_gpu as N
from electrolites import mrpt2_multistate as MS
from electrolites import mrpt2_ref as R

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


# ------------------------------------------------ 1. brute force
print('CH4 CASCI(4,4), 3 singlet roots vs brute force')
CH4 = """C 0.02 -0.01 0.03
H 0.63 0.62 0.64
H -0.66 -0.61 0.60
H -0.62 0.65 -0.63
H 0.60 -0.64 -0.69"""
BF = dict(metric='molcas', thresh=1e-10, dthresh=0., spin_project=False)
mol = gto.M(atom=CH4, basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASCI(mf, 4, 4)
mc.fcisolver.nroots = 3
mc.fcisolver.conv_tol = 1e-13
mc.fix_spin_(ss=0)
mc.kernel()
nc, na, ne = mc.ncore, mc.ncas, (2, 2)
cis = [np.asarray(c) for c in mc.ci]
E = np.asarray(mc.e_tot)
mo = mc.mo_coeff


def brute(states, kind='caspt2', fock_dm1=None, coupled=True):
    """B[I, J] = <I| H |Psi_J^(1)> in the full space."""
    if not isinstance(fock_dm1, (list, tuple)):
        fock_dm1 = [fock_dm1] * len(states)
    refs = [R.Reference(mol, mo, c, nc, na, ne, fock_dm1=d)
            for c, d in zip(states, fock_dm1)]
    sp = refs[0].full_space()
    m = len(states)
    b = np.zeros((m, m))
    for j, ref in enumerate(refs):
        S, B, V = ref.build(kind)
        psi = R.first_order(S, B, V, ref.vectors(), coupled=coupled)
        hpsi = sp.apply_2e(ref.h1, ref.eri,
                           psi.reshape(1, sp.na, sp.nb)).ravel()
        for i in range(m):
            b[i, j] = refs[i].c0.ravel() @ hpsi
    return b


b = brute(cis)
heff = np.diag(E) + .5 * (b + b.T)
ms = MS.MSCASPT2(mc, **BF)
ms.verbose = 0
ms.kernel()
err = abs(ms.heff - heff).max()
report('MS-CASPT2 H_eff', err < 1e-10, f'{err:.1e}')

dsa = sum(fci.direct_spin1.make_rdm1(c, na, ne) for c in cis) / len(cis)
ref = R.Reference(mol, mo, cis[0], nc, na, ne, fock_dm1=dsa)
fa = ref.fock[nc:nc + na, nc:nc + na]
fm = np.array([[np.einsum('tu,tu', fa, fci.direct_spin1.trans_rdm1(
    ci, cj, na, ne)) for cj in cis] for ci in cis])
_, u = np.linalg.eigh(.5 * (fm + fm.T))
rot = [sum(u[i, k] * cis[i] for i in range(3)) for k in range(3)]
h0 = u.T @ np.diag(E) @ u
b = brute(rot, fock_dm1=dsa)
heff = h0 + .5 * (b + b.T)
xms = MS.MSCASPT2(mc, xms=True, **BF)
xms.verbose = 0
xms.kernel()
# the rotated states are defined up to their signs
err = abs(abs(xms.heff) - abs(heff)).max()
report('XMS-CASPT2 |H_eff|', err < 1e-10, f'{err:.1e}')
err = abs(xms.e_tot - np.linalg.eigvalsh(heff)).max()
report('XMS-CASPT2 energies', err < 1e-10, f'{err:.1e}')

# XDW: the XMS rotation, each rotated state's Fock from the weighted
# densities sum_L w_KL D~_L (zeta 5 Eh^-2 here: off-diagonal weights
# 0.02-0.49 for these roots); RMS: zeta = inf, each its own density
dl = [fci.direct_spin1.make_rdm1(c, na, ne) for c in rot]
for zeta, name in ((5., 'XDW'), (np.inf, 'RMS')):
    hd = np.diag(h0)
    w = np.exp(-zeta * np.subtract.outer(hd, hd) ** 2) if np.isfinite(zeta) \
        else np.eye(3)
    w /= w.sum(axis=1, keepdims=True)
    b = brute(rot, fock_dm1=[sum(w[k, l] * dl[l] for l in range(3))
                             for k in range(3)])
    heff = h0 + .5 * (b + b.T)
    xdw = MS.MSCASPT2(mc, zeta=zeta, **BF)
    xdw.verbose = 0
    xdw.kernel()
    err = max(abs(abs(xdw.heff) - abs(heff)).max(),
              abs(xdw.e_tot - np.linalg.eigvalsh(heff)).max())
    wd = '' if not np.isfinite(zeta) else \
        f', off-diagonal weights {w[~np.eye(3, dtype=bool)].min():.2f}-' \
        f'{w[~np.eye(3, dtype=bool)].max():.2f}'
    report(f'{name}-CASPT2 |H_eff| and energies', err < 1e-10
           and abs(xdw.xdw_weights - w).max() < 1e-12, f'{err:.1e}{wd}')



def brute_msmr(states, fock_dm1, shift=0., coupled=True):
    """MS-MR: B[I, J] = <I| H |Psi_J^(1)>, Psi_J^(1) in the union of every
    state's FIC functions, H0 - E0_J = f - <J|f|J> (Shiozaki 2011 Eq. 9);
    diagonal with the shift correction - shift <Psi_J^(1)|Psi_J^(1)>."""
    refs = [R.Reference(mol, mo, c, nc, na, ne, fock_dm1=fock_dm1)
            for c in states]
    sp = refs[0].full_space()
    vecs = [r.vectors() for r in refs]
    X = {k: np.vstack([v[k] for v in vecs]) for k in R.CLASSES}
    FX = {k: sp.apply_1e(refs[0].fock, X[k].reshape(-1, sp.na, sp.nb))
          .reshape(X[k].shape) for k in R.CLASSES}
    Xo = {k: R.orthonormal_basis(X[k] @ X[k].T) for k in R.CLASSES}
    off = np.cumsum([0] + [Xo[k].shape[1] for k in R.CLASSES])
    m = len(states)
    b = np.zeros((m, m))
    for j, r in enumerate(refs):
        hc = sp.apply_2e(r.h1, r.eri, r.c0).ravel()
        bt = np.zeros((off[-1], off[-1]))
        rhs = np.zeros(off[-1])
        for p, k in enumerate(R.CLASSES):
            rhs[off[p]:off[p + 1]] = Xo[k].T @ X[k] @ hc
            for q, l_ in enumerate(R.CLASSES):
                if coupled or k == l_:
                    bt[off[p]:off[p + 1], off[q]:off[q + 1]] = Xo[k].T @ (
                        X[k] @ FX[l_].T - r.e0_fock * X[k] @ X[l_].T) @ Xo[l_]
        c = np.linalg.solve(.5 * (bt + bt.T) + shift * np.eye(len(rhs)),
                            -rhs)
        psi = sum(X[k].T @ (Xo[k] @ c[off[p]:off[p + 1]])
                  for p, k in enumerate(R.CLASSES))
        hpsi = sp.apply_2e(r.h1, r.eri, psi.reshape(1, sp.na, sp.nb)).ravel()
        for i in range(m):
            b[i, j] = refs[i].c0.ravel() @ hpsi
        b[j, j] -= shift * c @ c
    return b


for kw, name in ((dict(), ''), (dict(shift=0.2), ', shift 0.2'),
                 (dict(coupled=False), ', CASPT2-D')):
    b = brute_msmr(rot, dsa, **kw)
    heff = h0 + .5 * (b + b.T)
    mr = MS.MSCASPT2(mc, xms=True, msmr=True, conv_tol=1e-11, **BF, **kw)
    mr.verbose = 0
    mr.kernel()
    err = max(abs(abs(mr.heff) - abs(heff)).max(),
              abs(mr.e_tot - np.linalg.eigvalsh(heff)).max())
    report(f'XMS-CASPT2 MS-MR |H_eff| and energies{name}', err < 1e-10,
           f'{err:.1e}')
    if not kw:
        dmr = abs(mr.e_tot - xms.e_tot).max()
        report('  (MS-MR differs from SS-SR XMS)', dmr > 1e-6,
               f'{dmr:.1e} Eh')

# MS-MR with the IPEA shift (state-averaged density): one state is the
# single-state IPEA-CASPT2 (itself checked against ORCA); three states
# differ from SS-SR XMS with the same shift by about as much as without
for root in (0, 2):
    mr1 = MS.MSCASPT2(mc, states=[root], xms=True, msmr=True, ipea=0.25,
                      conv_tol=1e-11, **BF)
    mr1.verbose = 0
    mr1.kernel()
    e1 = []
    for ipea in (0.25, 0.):
        p1 = C.CASPT2(mc, root=root)
        p1.verbose = 0
        for k_, v_ in dict(BF, ipea=ipea, conv_tol=1e-11).items():
            setattr(p1, k_, v_)
        e1.append(p1.kernel())
    err = abs(mr1.e_tot[0] - (E[root] + e1[0]))
    report(f'MS-MR IPEA 0.25, root {root} alone == single-state IPEA',
           err < 1e-10, f'{err:.1e}  (IPEA moves E2 by {e1[0] - e1[1]:.1e})')
mri = MS.MSCASPT2(mc, xms=True, msmr=True, ipea=0.25, conv_tol=1e-11, **BF)
xmi = {d: MS.MSCASPT2(mc, xms=True, ipea=0.25, ipea_density=d,
                      conv_tol=1e-11, **BF) for d in ('fock', 'state')}
for o in [mri] + list(xmi.values()):
    o.verbose = 0
    o.kernel()
# (no reference for several states: the shift lives on the raw functions,
# and the union's functions of different states overlap -- the MS-MR and
# SS-SR XMS energies differ by 2e-3 Eh here, 4.6e-5 without the shift)
dmi = {d: abs(mri.e_tot - o.e_tot).max() for d, o in xmi.items()}
report('MS-MR IPEA 0.25 (3 states) vs SS-SR XMS, same IPEA density',
       dmi['fock'] < 5e-3,
       f'{dmi["fock"]:.1e} Eh (without IPEA {dmr:.1e}; SS-SR with each '
       f'state\'s own density {dmi["state"]:.1e})')

b = brute(cis, kind='dyall', coupled=False)
heff = np.diag(E) + .5 * (b + b.T)
qd = MS.QDNEVPT2(mc, contraction='fic', **BF)
qd.verbose = 0
qd.kernel()
err = abs(qd.heff - heff).max()
report('QD-NEVPT2 (FIC) H_eff', err < 1e-10, f'{err:.1e}')


# ------------------------------------------------ 2./3. ORCA
def sa_casscf(atom, nroots, guess=None):
    mol = gto.M(atom=atom, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 4, 4).state_average_([1 / nroots] * nroots)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-8
    mc.fix_spin_(ss=0)
    mo = None
    if guess:
        # minimal-basis CASSCF projected in (PySCF otherwise lands in a
        # higher SA-CASSCF solution of H4 than ORCA)
        mol0 = mol.copy()
        mol0.basis = guess
        mol0.build()
        mc0 = mcscf.CASSCF(scf.RHF(mol0).run(), 4, 4)
        mc0.state_average_([1 / nroots] * nroots).run()
        mo = mcscf.project_init_guess(mc, mc0.mo_coeff, prev_mol=mol0)
    mc.kernel(mo)
    return mc


CH2_A = 'C 0 0 0.1; H 0 0.98 -0.55; H 0 -0.98 -0.55'
CH2_B = 'C 0 0 0; H 0 1.0529 -0.2821; H 0 -1.0529 -0.2821'
H4 = 'H 0.5 0.53 0; H -0.5 0.53 0; H 0.5 -0.53 0; H -0.5 -0.53 0'

print('CH2 singlets, SA-3 CASSCF(4,4)/cc-pVDZ: per root vs ORCA 6.1.1')
mc = sa_casscf(CH2_A, 3)
err = abs(mc.e_states - [-38.8841770213, -38.8351386799,
                         -38.7366881466]).max()
report('E(SA-CASSCF)', err < 5e-8, f'{err:.1e}')
orca = {'CASPT2': [-0.10918897965528, -0.11606236660012, -0.11423550032454],
        'FIC-NEVPT2': [-0.10640655623720, -0.10827346808373,
                       -0.11118810727373],
        'SC-NEVPT2': [-0.10583998428394, -0.10769036244122,
                      -0.11024476253612]}
got = {k: [] for k in orca}
for r in range(3):
    a = C.CASPT2(mc, root=r)
    a.verbose = 0
    a.kernel()
    b_ = N.FICNEVPT2(mc, root=r)
    b_.verbose = 0
    b_.kernel()
    got['CASPT2'].append(a.e_corr)
    got['FIC-NEVPT2'].append(b_.e_corr)
    got['SC-NEVPT2'].append(b_.e_corr_sc)
for k in orca:
    err = np.array(got[k]) - orca[k]
    report(f'{k}, 3 roots', abs(err).max() < 3e-8,
           ' '.join(f'{x:+.1e}' for x in err))

QD = [
    ('CH2 singlets (HCH 112 deg), SA-3', CH2_A, 3, None,
     [-38.99001716425207, -38.94282904232699, -38.84693275050913],
     {(0, 2): 0.000339, (2, 0): 0.000038}),
    ('CH2 singlets (HCH 150 deg), SA-3', CH2_B, 3, None,
     [-38.96690615244016, -38.96162937265006, -38.90494273889969],
     {(0, 2): 0.000223, (2, 0): 0.000071}),
    ('H4 near square, SA-2', H4, 2, 'sto-3g',
     [-2.07593115738535, -1.98104160020020],
     {(0, 1): 0.004360, (1, 0): 0.004034}),
]
for label, atom, nroots, guess, e_ref, offd in QD:
    print(label + ' CASSCF(4,4)/cc-pVDZ: QD-NEVPT2 vs ORCA 6.1.1')
    mc = sa_casscf(atom, nroots, guess)
    qd = MS.QDNEVPT2(mc)
    qd.verbose = 0
    qd.kernel()
    err = qd.e_tot - e_ref
    report('QD-NEVPT2 energies', abs(err).max() < 3e-8,
           ' '.join(f'{x:+.1e}' for x in err))
    # ORCA's printed matrix is diag(E) + B, B up to the CI phases
    err = max(abs(abs(qd.b[k]) - v) for k, v in offd.items())
    report('off-diagonal |B| (6 decimals)', err < 6e-7, f'{err:.1e}')

# ------------------------------------------------ 4. H class in blocks
print('H2CO (distorted) CASCI(4,4)/cc-pVDZ, 3 roots: H class in blocks')
H2CO = '''C 0.02 0.01 -0.53
O -0.03 0.02 0.68
H 0.05 0.95 -1.12
H -0.08 -0.92 -1.15'''
mol = gto.M(atom=H2CO, basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASCI(mf, 4, 4)
mc.fcisolver.nroots = 3
mc.fcisolver.conv_tol = 1e-13
mc.kernel()
for label, make in (
        ('MS-CASPT2', lambda **k: MS.MSCASPT2(mc, conv_tol=1e-11, **k)),
        ('XMS-CASPT2', lambda **k: MS.MSCASPT2(mc, xms=True,
                                               conv_tol=1e-11, **k)),
        ('XMS-CASPT2 MS-MR', lambda **k: MS.MSCASPT2(
            mc, xms=True, msmr=True, conv_tol=1e-11, imag_shift=0.1, **k)),
        ('XMS-CASPT2 MS-MR, IPEA', lambda **k: MS.MSCASPT2(
            mc, xms=True, msmr=True, conv_tol=1e-11, ipea=0.25, **k)),
        ('QD-NEVPT2 (SC)', lambda **k: MS.QDNEVPT2(mc, **k)),
        ('QD-NEVPT2 (FIC)', lambda **k: MS.QDNEVPT2(mc, contraction='fic',
                                                    **k))):
    hs = make()
    hb = make(h_class='blocks', h_block_size=4)
    for o in (hs, hb):
        o.verbose = 0
        o.kernel()
    err = abs(hs.heff_raw - hb.heff_raw).max()
    off = abs(hs.heff_raw - np.diag(np.diag(hs.heff_raw))).max()
    report(f'{label} H_eff, H in blocks', err < 1e-11 and off > 1e-6,
           f'{err:.1e}  (largest coupling {off:.1e})')

print(f'\n{len(fails)} failure(s)'
      + (': ' + ', '.join(fails) if fails else ''))
raise SystemExit(1 if fails else 0)
