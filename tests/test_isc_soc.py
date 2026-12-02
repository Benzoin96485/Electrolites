"""Spin-orbit coupling between CASCI states (`electrolites/isc/soc.py`), CPU.

* the SOMF two-electron pieces from ``direct_mapdm`` equal contractions of
  the full ``int2e_p1vxp1`` tensor (STO-3G water);
* on an atom the one-centre exchange is the all-centre one;
* RI-J Coulomb is close to the exact one;
* the M_S-resolved matrix against ORCA 6.1.1 (ROHF, then CASSCF maxiter 1
  reading those orbitals, ``SOCFlags 1,0,0,0`` / ``1,4,3,0`` /
  ``RI-SOMF(1X)``), its numbers pinned here: CH2 singlet/triplet and a C1
  H2CN doublet/quartet, every element to 2e-3 cm-1 (ORCA prints three
  decimals) after one overall sign;
* the effective coupling is invariant to rotating the molecule.

The ORCA inputs are in `docs/SPIN_CROSSING_PLAN.md` §6.

    python tests/test_isc_soc.py
"""
import sys

import numpy as np
from pyscf import gto, scf

from electrolites.isc import soc

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


# --- integrals ----------------------------------------------------------------
print('SOMF integrals')
w = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
          basis='sto-3g', verbose=0)
rng = np.random.default_rng(3)
a = rng.normal(size=(w.nao, w.nao))
dm = a @ a.T / w.nao
eri = w.intor('int2e_p1vxp1', 3).reshape(3, *(w.nao,) * 4)
vj_ref = np.einsum('xijkl,lk->xij', eri, dm)
vk_ref = (np.einsum('xijkl,jk->xil', eri, dm)
          + np.einsum('xijkl,li->xkj', eri, dm))
vj, vk = soc._jk_p1vxp1(w, dm)
report('J, K == full-tensor contractions',
       np.abs(vj - vj_ref).max() < 1e-12 and np.abs(vk - vk_ref).max() < 1e-12)

c = gto.M(atom='C 0 0 0', basis='def2-svp', spin=2, verbose=0)
dmc = scf.ROHF(c).run().make_rdm1()
z_all = soc.somf_integrals(c, dmc, ('exact', 'exact'))
z_1c = soc.somf_integrals(c, dmc, ('exact', 'onecenter'))
report('atom: one-centre exchange == all-centre', np.abs(z_all - z_1c).max() < 1e-14)

# --- against ORCA -------------------------------------------------------------
print('M_S-resolved matrix vs ORCA 6.1.1 (def2-TZVP, cm-1)')
CH2 = '''C   0.000000   0.000000   0.105000
H   0.000000   0.990000  -0.315000
H   0.000000  -0.990000  -0.315000'''
H2CN = '''C   0.000000   0.000000   0.000000
N   0.020000   0.050000   1.250000
H   0.950000   0.100000  -0.560000
H  -0.900000   0.300000  -0.580000'''
# ORCA: <low S, M | H_SO | high S, M'>, (M, M') -> value
ORCA = {
    ('ch2', '1e'): {(0, 1): -13.133, (0, -1): -13.133},
    ('ch2', 'exact'): {(0, 1): -6.619, (0, -1): -6.619},
    ('ch2', 'ri1x'): {(0, 1): -6.849, (0, -1): -6.849},
    ('h2cn', '1e'): {(.5, 1.5): -0.419 - 3.807j, (.5, .5): -0.151j,
                     (.5, -.5): -0.242 + 2.198j, (-.5, .5): -0.242 - 2.198j,
                     (-.5, -.5): -0.151j, (-.5, -1.5): -0.419 + 3.807j},
    ('h2cn', 'exact'): {(.5, 1.5): -0.257 - 2.331j, (.5, .5): -0.092j,
                        (.5, -.5): -0.148 + 1.346j, (-.5, .5): -0.148 - 1.346j,
                        (-.5, -.5): -0.092j, (-.5, -1.5): -0.257 + 2.331j},
    ('h2cn', 'ri1x'): {(.5, 1.5): -0.248 - 2.250j, (.5, .5): -0.091j,
                       (.5, -.5): -0.143 + 1.299j, (-.5, .5): -0.143 - 1.299j,
                       (-.5, -.5): -0.091j, (-.5, -1.5): -0.248 + 2.250j},
}
systems = {'ch2': (CH2, 2, 2, 2, 0, 1), 'h2cn': (H2CN, 3, 3, 3, 0.5, 1.5)}
mfs = {}
for name, (xyz, spin2, ncas, nel, slo, shi) in systems.items():
    mol = gto.M(atom=xyz, basis='def2-tzvp', spin=spin2, verbose=0)
    mf = scf.ROHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    mfs[name] = mf
    for meth in ('1e', 'exact', 'ri1x'):
        r = soc.soc_between(mf, ncas, nel, slo, shi, method=meth)
        ref = np.zeros_like(r.matrix)
        for (m, mp), v in ORCA[(name, meth)].items():
            ref[r.ms_low.index(m), r.ms_high.index(mp)] = v
        dev = min(np.abs(sgn * r.matrix - ref).max() for sgn in (1, -1))
        report(f'{name} {meth:5s} every element == ORCA', dev < 2e-3,
               f'max dev {dev:.4f}, eff {r.representations["effective"]:.3f}')

# --- invariance -------------------------------------------------------------
print('invariance')
q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
mol = mfs['h2cn'].mol
rot = mol.copy()
rot.atom = [(mol.atom_symbol(i), mol.atom_coord(i) @ q.T) for i in range(mol.natm)]
rot.unit = 'Bohr'
rot.build()
mf_r = scf.ROHF(rot)
mf_r.conv_tol = 1e-11
mf_r.kernel()
r0 = soc.soc_between(mfs['h2cn'], 3, 3, 0.5, 1.5, method='exact')
r1 = soc.soc_between(mf_r, 3, 3, 0.5, 1.5, method='exact')
report('effective SOC invariant to rotation',
       abs(r0.representations['effective'] - r1.representations['effective']) < 1e-6,
       f'{r0.representations["effective"]:.6f} vs {r1.representations["effective"]:.6f}')

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
