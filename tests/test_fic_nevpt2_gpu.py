"""FIC-NEVPT2 (and its SC-NEVPT2 by-product) on the GPU
(``electrolites.fic_nevpt2_gpu``):

1. against the brute-force full-determinant-space reference
   (``mrpt2_ref``, Dyall H0) on CASCI references, closed and open shell,
   class by class; the SC energy against PySCF's SC-NEVPT2;
2. against ORCA 6.1.1 (FIC_NEVPT2, NoRI, D3TPre = D4TPre = 0; numbers
   copied from the outputs): CH2 triplet CAS(2,2) / CAS(4,4), H2O
   CAS(2,2) in STO-3G; CH2 triplet CAS(4,4) and N2 CAS(6,6) in cc-pVDZ,
   N2 also with ORCA's FrozenCore;
3. SC against PySCF's SC-NEVPT2 on CH2 triplet CAS(4,4)/cc-pVDZ (no
   degenerate orbitals: SC is not invariant to rotations among
   degenerate core or virtual orbitals, so symmetric molecules differ
   by ~1e-6 between codes);
4. the density-fitted path on a GPU DF-CASSCF reference, also with
   every GPU term through cuTENSOR (``mrpt2_sym.CUTENSOR_MIN = 0``);
5. the H class in blocks of virtuals (``h_class='blocks'``) on every
   ORCA case and the DF case: same FIC and SC class energies.

    python tests/test_fic_nevpt2_gpu.py
"""
import time

from pyscf import gto, scf, mcscf, mrpt

from electrolites import fic_nevpt2_gpu as N
from electrolites import mrpt2_sym as M
from electrolites import mrpt2_ref as R

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


def run(mc, **kw):
    pt = N.FICNEVPT2(mc)
    pt.verbose = 0
    for k, v in kw.items():
        setattr(pt, k, v)
    pt.kernel()
    return pt


# ------------------------------------------------ 1. brute force
CH4 = """C 0.02 -0.01 0.03
H 0.63 0.62 0.64
H -0.66 -0.61 0.60
H -0.62 0.65 -0.63
H 0.60 -0.64 -0.69"""
BF = dict(metric='molcas', thresh=1e-10, dthresh=0., spin_project=False)
for label, spin, nelecas in (('CH4 CASCI(4,4) singlet', 0, (2, 2)),
                             ('CH4 CASCI(4,4) triplet', 2, (3, 1))):
    print(label + ' vs brute force')
    mol = gto.M(atom=CH4, basis='sto-3g', spin=spin, verbose=0)
    mf = (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 4, nelecas)
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    ref = R.Reference(mol, mc.mo_coeff, mc.ci, mc.ncore, mc.ncas, nelecas)
    S, B, V = ref.build('dyall')
    e2, cls = R.solve(S, B, V, coupled=False)
    pt = run(mc, **BF)
    err = max(abs(pt.e_class[k] - cls[k]) for k in cls)
    report('FIC-NEVPT2 per class', err < 1e-12, f'{err:.1e}')
    report('FIC-NEVPT2 total', abs(pt.e_corr - e2) < 1e-12,
           f'{pt.e_corr - e2:.1e}')
    if spin == 0:
        e_sc = mrpt.NEVPT(mc).kernel()
        report('SC-NEVPT2 vs PySCF', abs(pt.e_corr_sc - e_sc) < 1e-10,
               f'{pt.e_corr_sc - e_sc:.1e}')

# ------------------------------------------------ 2. ORCA
CH2 = """C 0.0 0.0 0.1
H 0.0 0.98 -0.55
H 0.0 -0.98 -0.55"""
H2O = """O 0 0 0
H 0 0.757 0.587
H 0 -0.757 0.587"""
N2 = """N 0 0 0
N 0 0 1.12"""
# (label, atom, basis, spin, (nel, norb), E(CASSCF), [(nfrozen, E2, tol)])
# The CASSCF agrees to ~2e-9; class energies differ by up to 5e-8 (with
# opposite signs) from tiny orbital differences, the totals by <= 2e-8.
ORCA = [
    ('CH2 triplet CAS(2,2)/STO-3G', CH2, 'sto-3g', 2, (2, 2), -38.416913296,
     [(0, -0.03008419326446, 1e-8)]),
    ('H2O CAS(2,2)/STO-3G', H2O, 'sto-3g', 0, (2, 2), -74.964316496,
     [(0, -0.03273748093882, 1e-8)]),
    ('CH2 triplet CAS(4,4)/STO-3G', CH2, 'sto-3g', 2, (4, 4), -38.422116072,
     [(0, -0.02870358547977, 1e-8)]),
    ('CH2 triplet CAS(4,4)/cc-pVDZ', CH2, 'cc-pvdz', 2, (4, 4),
     -38.913270990, [(0, -0.09425675576712, 3e-8)]),
    ('N2 CAS(6,6)/cc-pVDZ', N2, 'cc-pvdz', 0, (6, 6), -109.090719613,
     [(0, -0.15796295478768, 3e-8), (2, -0.15374376343127, 3e-8)]),
]
mc_ch2dz = None
for label, atom, basis, spin, cas, e_cas, cases in ORCA:
    print(label + ' vs ORCA 6.1.1')
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, cas[1], cas[0])
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-7
    mc.max_cycle_macro = 200
    s = spin / 2
    mc.fix_spin_(ss=s * (s + 1))
    mc.kernel()
    report('E(CASSCF)', abs(mc.e_tot - e_cas) < 5e-9,
           f'{mc.e_tot - e_cas:+.1e}')
    for nf, e_ref, tol in cases:
        t0 = time.time()
        pt = run(mc, nfrozen=nf)
        report(f'FIC-NEVPT2' + (f' (nfrozen {nf})' if nf else ''),
               abs(pt.e_corr - e_ref) < tol,
               f'{pt.e_corr - e_ref:+.1e}  ({time.time() - t0:.1f} s)')
        pb = run(mc, nfrozen=nf, h_class='blocks', h_block_size=2)
        err = max(max(abs(pb.e_class[k] - pt.e_class[k]),
                      abs(pb.e_class_sc[k] - pt.e_class_sc[k]))
                  for k in pt.e_class)
        report('  same with H in blocks (FIC, SC per class)', err < 1e-12,
               f'{err:.1e}')
    if label.startswith('CH2 triplet CAS(4,4)/cc'):
        mc_ch2dz, pt_ch2dz = mc, pt

# ------------------------------------------------ 3. SC vs PySCF
print('CH2 triplet CAS(4,4)/cc-pVDZ: SC-NEVPT2 vs PySCF')
e_sc = mrpt.NEVPT(mc_ch2dz).kernel()
report('SC-NEVPT2', abs(pt_ch2dz.e_corr_sc - e_sc) < 1e-8,
       f'{pt_ch2dz.e_corr_sc - e_sc:+.1e}')

# ------------------------------------------------ 4. DF
print('N2 CAS(6,6)/cc-pVDZ, GPU DF-CASSCF reference')
from electrolites import casscf_gpu  # noqa: E402
mol = gto.M(atom=N2, basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).density_fit().run(conv_tol=1e-12)
mc = casscf_gpu.CASSCF(mf, 6, 6)
mc.conv_tol = 1e-11
mc.kernel()
pt = run(mc)
e_df = pt.e_corr
e_ex = run(mc, density_fit=False).e_corr
report('DF vs exact integrals (same orbitals)', abs(e_df - e_ex) < 1e-4,
       f'{e_df - e_ex:+.1e}')
cut, M.CUTENSOR_MIN = M.CUTENSOR_MIN, 0
pc = run(mc)
M.CUTENSOR_MIN = cut
err = max(abs(pc.e_corr - pt.e_corr), abs(pc.e_corr_sc - pt.e_corr_sc))
report('DF, all terms via cuTENSOR (FIC and SC)', err < 1e-11, f'{err:.1e}')
pb = run(mc, h_class='blocks', h_block_size=5)
err = max(abs(pb.e_corr - pt.e_corr), abs(pb.e_corr_sc - pt.e_corr_sc))
report('DF, H in blocks (FIC and SC)', err < 1e-12, f'{err:.1e}')

print(f'\n{len(fails)} failure(s)'
      + (': ' + ', '.join(fails) if fails else ''))
raise SystemExit(1 if fails else 0)
