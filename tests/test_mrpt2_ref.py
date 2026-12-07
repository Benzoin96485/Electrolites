"""The brute-force FIC-CASPT2 / FIC-NEVPT2 reference
(``electrolites.mrpt2_ref``, docs/MRPT2_PLAN.md section 5.1) against ORCA
6.1.1 (FIC_CASPT2 / FIC_NEVPT2, NoRI, NoFrozenCore, D3TPre = D4TPre = 0,
NThresh 1e-10, IPEA shift 0; numbers copied from the ORCA outputs).

    python tests/test_mrpt2_ref.py
"""
import numpy as np
from pyscf import gto, scf, mcscf

from electrolites import mrpt2_ref as R

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


CH2 = """C 0.0 0.0 0.1
H 0.0 0.98 -0.55
H 0.0 -0.98 -0.55"""
H2O = """O 0 0 0
H 0 0.757 0.587
H 0 -0.757 0.587"""

# ORCA class names: V1_i = A, V2_ij = B, Vm1_a = C, V0_ia = D, V1_ija = E,
# Vm2_ab = F, Vm1_iab = G, V0_ijab = H
ORCA = {
    'CH2 triplet CAS(2,2)': dict(
        atom=CH2, spin=2, cas=(2, 2), e_cas=-38.416913296,
        caspt2=-0.03132477583108, nevpt2=-0.03008419326446,
        cls=dict(A=0., B=0., C=0., D=-0.003875748, E=-0.002913376, F=0.,
                 G=-0.002453996, H=-0.021846583)),
    'H2O CAS(2,2)': dict(
        atom=H2O, spin=0, cas=(2, 2), e_cas=-74.964316496,
        caspt2=-0.03446891318039, nevpt2=-0.03273748093882,
        cls=dict(A=0., B=-0.009330947, C=0., D=-0.000029238, E=-0.013186691,
                 F=-0.000187121, G=-0.000002200, H=-0.011732652)),
    'CH2 triplet CAS(4,4)': dict(
        atom=CH2, spin=2, cas=(4, 4), e_cas=-38.422116072,
        caspt2=-0.02833475735911, nevpt2=-0.02870358547977,
        cls=dict(A=-0.003780186, B=-0.003485638, C=-0.002548290,
                 D=-0.011788965, E=-0.000000553, F=-0.005458523,
                 G=-0.000045468, H=-0.001053817)),
}

for label, d in ORCA.items():
    print(label)
    mol = gto.M(atom=d['atom'], basis='sto-3g', spin=d['spin'], verbose=0)
    mf = (scf.ROHF(mol) if d['spin'] else scf.RHF(mol)).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, d['cas'][1], d['cas'][0])
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-7
    mc.max_cycle_macro = 200
    s = d['spin'] / 2
    mc.fix_spin_(ss=s * (s + 1))
    mc.kernel()
    report('E(CASSCF)', abs(mc.e_tot - d['e_cas']) < 5e-9,
           f'{mc.e_tot - d["e_cas"]:.1e}')
    ref = R.Reference(mol, mc.mo_coeff, mc.ci, mc.ncore, mc.ncas,
                      mc.nelecas)
    report('full-space <0|H|0> = E(CAS)',
           abs(ref.energy_ref() - mc.e_tot) < 1e-10)
    S, B, V = ref.build('caspt2')
    e_d, cls = R.solve(S, B, V, coupled=False)
    err = max(abs(cls[k] - v) for k, v in d['cls'].items())
    report('CASPT2-D per class', err < 2e-8, f'{err:.1e}')
    e2, _ = R.solve(S, B, V)
    report('FIC-CASPT2', abs(e2 - d['caspt2']) < 1e-8,
           f'{e2:.10f} vs {d["caspt2"]:.10f}')
    S, B, V = ref.build('dyall')
    blk = max(abs(B[k, l]).max() for k in R.CLASSES for l in R.CLASSES
              if k != l and B[k, l].size)
    report('Dyall H0 has no inter-class blocks', blk < 1e-12, f'{blk:.1e}')
    e2, _ = R.solve(S, B, V, coupled=False)
    report('FIC-NEVPT2', abs(e2 - d['nevpt2']) < 1e-8,
           f'{e2:.10f} vs {d["nevpt2"]:.10f}')

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails else ''))
raise SystemExit(1 if fails else 0)
