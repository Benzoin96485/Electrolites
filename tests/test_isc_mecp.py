"""Singlet/triplet minimum-energy crossing point (`electrolites/isc/mecp.py`).

CH2, HF/def2-SVP (RHF singlet, UHF triplet), from the same start as an
ORCA 6.1.1 ``SurfCrossOpt TightOpt`` run (`docs/SPIN_CROSSING_PLAN.md` §6),
whose geometry is pinned here:

* converges; the gap and the Lagrangian gradient vanish; g1 and g2 are
  collinear (a stationary point of E1 on the seam);
* C-H and H-C-H agree with ORCA (ORCA stops at a 1.8e-5 Eh gap);
* the same point is found with the two states swapped;
* on the GPU (GPU4PySCF, when a device is present) the same point as on
  the CPU.

    python tests/test_isc_mecp.py
"""
import sys

import numpy as np
from pyscf import gto, scf

from electrolites.isc import mecp

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


START = '''C   0.000000   0.000000   0.105000
H   0.000000   0.990000  -0.315000
H   0.000000  -0.990000  -0.315000'''
ORCA_XYZ = np.array([[0.0, 0.0, 0.43515974261619],
                     [0.0, 0.70415490493761, -0.48007987130809],
                     [0.0, -0.70415490493759, -0.48007987130810]])   # angstrom
BOHR = 0.52917721092


def internal(c):
    r1, r2 = c[1] - c[0], c[2] - c[0]
    a = np.degrees(np.arccos(r1 @ r2 / np.linalg.norm(r1) / np.linalg.norm(r2)))
    return np.linalg.norm(r1), np.linalg.norm(r2), a


def states(mod_scf):
    m1 = gto.M(atom=START, basis='def2-svp', spin=0, verbose=0)
    m3 = gto.M(atom=START, basis='def2-svp', spin=2, verbose=0)
    s1, s3 = mod_scf.RHF(m1), mod_scf.UHF(m3)
    s1.conv_tol = s3.conv_tol = 1e-11
    return mecp.scanner(s3), mecp.scanner(s1), m3.atom_coords()


print('CH2 HF/def2-SVP, CPU')
t, s, x0 = states(scf)
res = mecp.optimize(t, s, x0, log=None)
g1, g2 = res.g1.ravel(), res.g2.ravel()
cos = g1 @ g2 / np.linalg.norm(g1) / np.linalg.norm(g2)
report('converged', res.converged, f'{res.nsteps} steps')
report('gap and Lagrangian gradient vanish',
       abs(res.gap) < 1e-8 and res.history[-1]['gmax'] < 1e-6,
       f'gap {res.gap:.1e}, |g_L| {res.history[-1]["gmax"]:.1e}')
report('g1, g2 collinear', abs(abs(cos) - 1) < 1e-8, f'cos {cos:.10f}')
ours = internal(res.coords * BOHR)
orca = internal(ORCA_XYZ)
report('C-H, H-C-H == ORCA SurfCrossOpt',
       abs(ours[0] - orca[0]) < 1e-4 and abs(ours[2] - orca[2]) < 0.02,
       f'{ours[0]:.5f} A {ours[2]:.3f} deg vs {orca[0]:.5f} A {orca[2]:.3f} deg')
t, s, x0 = states(scf)
swap = mecp.optimize(s, t, x0, log=None)
report('same MECP with the states swapped',
       swap.converged and abs(internal(swap.coords * BOHR)[2] - ours[2]) < 1e-4
       and abs(swap.e1 - res.e2) < 1e-8)

try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
    from gpu4pyscf import scf as gscf
except Exception:
    gscf = None
if gscf is not None:
    print('GPU4PySCF')
    t, s, x0 = states(gscf)
    gres = mecp.optimize(t, s, x0, log=None)
    report('GPU == CPU MECP',
           gres.converged and np.abs(gres.coords - res.coords).max() < 1e-5
           and abs(gres.e1 - res.e1) < 1e-8,
           f'max |dx| {np.abs(gres.coords - res.coords).max():.1e} bohr')
else:
    print('  skip GPU: no cupy device / gpu4pyscf')

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
