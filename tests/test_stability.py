"""GPU stability analysis (`electrolites/stability.py`) against PySCF 2.13.

For each case the same mean field is converged on the GPU and on the CPU,
then both analyses run; PySCF's lowest eigenvalues are captured from its
``lib.davidson`` calls, ours from ``stability.LAST``.  Checked: the lowest
eigenvalue of every analysis (to 1e-5, the Davidson's own resolution), the
stable/unstable verdicts, and -- for an unstable case -- that the rotated
orbitals lead an SCF to a lower energy, as PySCF's do.

    python tests/test_stability.py
"""
import sys

import numpy as np

import electrolites
electrolites.enable('stability')
from electrolites import stability                          # noqa: E402

from pyscf import gto, lib                                  # noqa: E402
from pyscf import scf as cscf, dft as cdft                   # noqa: E402
from pyscf.scf import stability as stab_cpu                 # noqa: E402
from gpu4pyscf import scf, dft                              # noqa: E402

fails = []
TOL = 1e-5


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:58s} {detail}', flush=True)


CPU_EIGS = []
_dav = lib.davidson


def _recording_davidson(*args, **kwargs):
    e, v = _dav(*args, **kwargs)
    CPU_EIGS.append(np.atleast_1d(e)[0])
    return e, v


stab_cpu.lib.davidson = _recording_davidson

def _dense_uhf2ghf_lowest(mf):
    """Lowest real eigenvalue of the UHF -> GHF operator, from its dense
    matrix (one batched product on the identity)."""
    import cupy as cp
    ops = []
    orig = stability._davidson

    def capture(hop, hdiag, *args, **kwargs):
        ops.append((hop, hdiag))
        return orig(hop, hdiag, *args, **kwargs)
    stability._davidson = capture
    try:
        stability.uhf_external(mf)
    finally:
        stability._davidson = orig
    hop, hd = ops[1]
    H = hop(cp.eye(hd.size)).get().T
    return np.sort(np.linalg.eigvals(H).real)[0]


water = gto.M(atom='O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467',
              basis='def2-svp', verbose=0)
n2 = gto.M(atom='N 0 0 0; N 0 0 2.0', basis='6-31g', verbose=0)
cation = gto.M(atom='O 0 0 0.1; H 0 0.76 -0.45; H 0 -0.76 -0.45',
               basis='def2-svp', charge=1, spin=1, verbose=0)

CASES = [
    # label, gpu builder, cpu builder, kinds (in PySCF's call order)
    ('water RHF', lambda: scf.RHF(water), lambda: cscf.RHF(water),
     ['rhf_internal', 'rhf_real2complex', 'rhf_external']),
    ('water B3LYP', lambda: dft.RKS(water, xc='b3lyp'),
     lambda: cdft.RKS(water, xc='b3lyp'),
     ['rhf_internal', 'rhf_real2complex', 'rhf_external']),
    ('water DF-PBE0', lambda: dft.RKS(water, xc='pbe0').density_fit(),
     lambda: cdft.RKS(water, xc='pbe0').density_fit(),
     ['rhf_internal', 'rhf_real2complex', 'rhf_external']),
    ('water wB97X', lambda: dft.RKS(water, xc='wb97x'),
     lambda: cdft.RKS(water, xc='wb97x'),
     ['rhf_internal', 'rhf_real2complex', 'rhf_external']),
    ('water HSE06', lambda: dft.RKS(water, xc='hse06'),
     lambda: cdft.RKS(water, xc='hse06'),
     ['rhf_internal', 'rhf_real2complex', 'rhf_external']),
    ('water DF-CAM-B3LYP', lambda: dft.RKS(water, xc='camb3lyp').density_fit(),
     lambda: cdft.RKS(water, xc='camb3lyp').density_fit(),
     ['rhf_internal', 'rhf_real2complex', 'rhf_external']),
    ('N2 (2.0 A) RHF', lambda: scf.RHF(n2), lambda: cscf.RHF(n2),
     ['rhf_internal', 'rhf_real2complex', 'rhf_external']),
    ('H2O+ UHF', lambda: scf.UHF(cation), lambda: cscf.UHF(cation),
     ['uhf_internal', 'uhf_real2complex', 'uhf_external']),
    ('H2O+ UKS B3LYP', lambda: dft.UKS(cation, xc='b3lyp'),
     lambda: cdft.UKS(cation, xc='b3lyp'),
     ['uhf_internal', 'uhf_real2complex', 'uhf_external']),
    ('H2O+ UKS wB97X', lambda: dft.UKS(cation, xc='wb97x'),
     lambda: cdft.UKS(cation, xc='wb97x'),
     ['uhf_internal', 'uhf_real2complex', 'uhf_external']),
]

for label, gmk, cmk, kinds in CASES:
    print(label)
    external = len(kinds) > 1
    g = gmk().run(conv_tol=1e-10)
    c = cmk().run(conv_tol=1e-10)
    stability.LAST.clear()
    CPU_EIGS.clear()
    # tol 1e-8 on both: PySCF's default (1e-4) stops its Davidson at a
    # residual of 1e-2, which is looser than the comparison
    _, _, gi, ge = g.stability(external=external, return_status=True, tol=1e-8)
    _, _, ci, ce = c.stability(external=external, return_status=True, tol=1e-8)
    for kind, ref in zip(kinds, CPU_EIGS):
        got = stability.LAST[kind][0]
        if kind == 'uhf_external' and 'UKS' in label:
            # not symmetric: PySCF's symmetric Davidson is only good to
            # ~1e-4 here; the exact answer is the lowest real eigenvalue of
            # the operator, taken from the dense matrix
            exact = _dense_uhf2ghf_lowest(g)
            report(f'{kind} lowest eig vs dense (non-symmetric)',
                   abs(got - exact) < TOL, f'{got:+.6f} vs {exact:+.6f}')
            report(f'{kind} lowest eig vs PySCF, loosely', abs(got - ref) < 1e-4,
                   f'{got:+.6f} vs {ref:+.6f}')
            continue
        report(f'{kind} lowest eig', abs(got - ref) < TOL,
               f'{got:+.6f} vs {ref:+.6f}')
    report('verdicts', (gi, ge) == (ci, ce), f'{(gi, ge)} vs {(ci, ce)}')

print('ROHF/ROKS: exact product against finite differences of the energy')
import cupy as cp                                          # noqa: E402
from cupyx.scipy.linalg import expm                        # noqa: E402


def _rohf_energy(mf, k):
    c = mf.mo_coeff @ expm(k)
    dm = mf.make_rdm1(c, mf.mo_occ)
    return float(mf.energy_tot(dm, mf.get_hcore(), mf.get_veff(mf.mol, dm)))


def _kappa(mf, x):
    a, b = mf.mo_occ > 0, mf.mo_occ == 2
    k = cp.zeros((a.size, a.size))
    k[(~a[:, None] & a) | (~b[:, None] & b)] = x
    return k - k.T


def _curvature(mf, x, h):
    """Five-point second derivative of the energy along x."""
    k = _kappa(mf, x)
    e = [_rohf_energy(mf, t*h*k) for t in (2, 1, 0, -1, -2)]
    return (-e[0] + 16*e[1] - 30*e[2] + 16*e[3] - e[4]) / (12*h*h)


def _pcm(mf):
    mf = mf.PCM()
    mf.with_solvent.method, mf.with_solvent.eps = 'C-PCM', 78.4
    return mf


for label, make in (
        ('H2O+ ROHF', lambda: scf.ROHF(cation)),
        ('H2O+ DF-ROHF', lambda: scf.ROHF(cation).density_fit()),
        ('H2O+ ROKS wB97X', lambda: dft.ROKS(cation, xc='wb97x')),
        ('H2O+ ROHF C-PCM', lambda: _pcm(scf.ROHF(cation))),
        ('H2O+ ROKS PBE0 C-PCM', lambda: _pcm(dft.ROKS(cation, xc='pbe0')))):
    for state, cycles in (('unconverged', 1), ('converged', 50)):
        g = make()
        g.max_cycle = cycles
        g.run(conv_tol=1e-10)
        solvent = getattr(g, 'with_solvent', None)
        if solvent is not None:
            solvent.equilibrium_solvation = True
        _, hop, _ = stability._rohf_product(g)
        n = int(_kappa(g, 1.).__abs__().sum()) // 2
        x = cp.asarray(np.random.default_rng(3).normal(size=(2, n)))
        x /= cp.linalg.norm(x, axis=1)[:, None]
        hx = hop(x)
        exact = float(x[0] @ hx[0])
        err = [_curvature(g, x[0], h) - exact for h in (2e-2, 1e-2)]
        report(f'{label} {state}: symmetry', abs(float(x[0] @ hx[1] - x[1] @ hx[0])) < 1e-10)
        report(f'{label} {state}: x.H.x', max(map(abs, err)) < 2e-5 and abs(err[1]) < 2e-6,
               f'{exact:.6f}, errors {err[0]:+.1e} {err[1]:+.1e}')
    e = g.stability(return_status=True, tol=1e-8)
    dense = np.linalg.eigvalsh(hop(cp.eye(n)).get())[0]
    report(f'{label}: lowest eig vs dense', abs(stability.LAST['rohf_internal'][0] - dense) < TOL,
           f"{stability.LAST['rohf_internal'][0]:+.6f} vs {dense:+.6f}, stable {e[2]}")

print('O2 ROHF is a saddle point that the upstream product calls stable')
o2 = gto.M(atom='O 0 0 0; O 0 0 1.2', basis='def2-svp', spin=2, verbose=0)
g = scf.ROHF(o2)
g.conv_tol_grad = 1e-8
g.run(conv_tol=1e-12)
c = cscf.ROHF(o2)
c.conv_tol_grad = 1e-8
c.run(conv_tol=1e-12)
CPU_EIGS.clear()
upstream = c.stability(return_status=True, tol=1e-8)[2]
mo, _, stable, _ = g.stability(return_status=True, tol=1e-8)
low = stability.LAST['rohf_internal'][0]
_, hop, _ = stability._rohf_product(g)
w, u = np.linalg.eigh(hop(cp.eye(int(_kappa(g, 1.).__abs__().sum()) // 2)).get())
fd = _curvature(g, cp.asarray(u[:, 0]), 1e-2)
report('verdicts: here unstable, PySCF stable', upstream and not stable,
       f'{low:+.6f} vs PySCF {CPU_EIGS[0]:+.6f}')
report('lowest eig is -0.012126', abs(low + 0.012126) < TOL)
report('lowest eig vs energy differences', abs(low - fd) < 2e-6, f'{fd:+.6f}')
new = scf.ROHF(o2).run(g.make_rdm1(mo, g.mo_occ), conv_tol=1e-11)
report('ROHF from the rotated orbitals is lower', new.e_tot < g.e_tot - 1e-5,
       f'{new.e_tot:.8f} vs {g.e_tot:.8f}')

print('unstable N2: the rotated orbitals lower the UHF energy')
g = scf.RHF(n2).run(conv_tol=1e-10)
(mo_i, mo_e, si, se) = g.stability(external=True, return_status=True)
u = scf.UHF(n2)
dm = u.make_rdm1(mo_e, (g.mo_occ / 2, g.mo_occ / 2)) if not se else None
if dm is not None:
    e_u = u.run(dm, conv_tol=1e-10).e_tot
    report('UHF from the rotated orbitals is lower', e_u < g.e_tot - 1e-4,
           f'{e_u:.8f} vs RHF {g.e_tot:.8f}')
else:
    report('N2 at 2.0 A is RHF->UHF unstable', False)

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
