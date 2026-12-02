"""The spin-crossing workflow, SI4-SI6 (`electrolites/isc/workflow.py`).

CH2 singlet/triplet at HF/def2-SVP without density fitting, against ORCA
6.1.1 (``NoRI VeryTightSCF``; `docs/SPIN_CROSSING_PLAN.md` §6), whose
numbers are pinned here:

* SI4 -- each minimum (ORCA ``TightOpt Freq``): energy, harmonic
  frequencies, ZPE, geometry; the reference is the state of lower E + ZPE;
* the MECP the chain finds equals ORCA's ``SurfCrossOpt`` point;
* SI5 -- at ORCA's MECP geometry, :func:`workflow.crossing_analysis` (our
  gradients and analytic Hessians) against the same seam analysis of
  ORCA's ``SurfCrossNumFreq`` Hessians and ``EnGrad`` gradients:
  transverse frequencies, reduced mass, |dg|, mean gradient;
* SI6 -- a rerun reads every checkpoint and runs no SCF; changing only the
  temperatures recomputes only the kinetics; an interrupted MECP resumes
  from its last point; the NAST input the workflow exports, run through
  NAST (``NAST_EXE``), reproduces the workflow's NAST-convention rates,
  and the ``zpe = 1`` export gives the same rates as the ``zpe = 0`` one.

Runs on the GPU when GPU4PySCF has a device, on the CPU otherwise
(``ISC_DEVICE=cpu`` forces the CPU).

    python tests/test_isc_workflow.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from electrolites.isc import electronic as el
from electrolites.isc import nast_io, seam
from electrolites.isc import workflow as W

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


DEVICE = os.environ.get('ISC_DEVICE')
if DEVICE is None:
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
        import gpu4pyscf  # noqa: F401
        DEVICE = 'gpu'
    except Exception:
        DEVICE = 'cpu'

BOHR = el.BOHR
START = [['C', 0.0, 0.0, 0.105], ['H', 0.0, 0.99, -0.315],
         ['H', 0.0, -0.99, -0.315]]

# --- ORCA 6.1.1, HF/def2-SVP NoRI VeryTightSCF ------------------------------
ORCA_MIN = {   # TightOpt Freq: E (Eh), frequencies (cm-1)
    'singlet': (-38.845288993329, [1487.67, 3142.89, 3212.57]),
    'triplet': (-38.894566117704, [1199.33, 3287.91, 3504.41]),
}
# SurfCrossOpt TightOpt (the point of tests/test_isc_mecp.py), angstrom
ORCA_MECP = np.array([[0.0, 0.0, 0.43515974261619],
                      [0.0, 0.70415490493761, -0.48007987130809],
                      [0.0, -0.70415490493759, -0.48007987130810]])
# seam.analyze on ORCA's SurfCrossNumFreq Hessians and EnGrad gradients
# at ORCA_MECP (Lagrange effective Hessian)
ORCA_SEAM = {'frequencies_cm1': [2738.509862600851, 2795.550899209953],
             'redmass_amu': 1.1208615621490179, 'grad': 0.07001089859952742,
             'gradmean': 0.1299750000123563}

print(f'CH2 singlet/triplet, HF/def2-SVP, no density fitting, {DEVICE}')
tmp = tempfile.mkdtemp(prefix='isc_wf_')
inp = {'atoms': START, 'charge': 0, 'low': 0, 'high': 2,
       'method': {'xc': 'hf', 'basis': 'def2-svp', 'disp': None,
                  'density_fit': False, 'conv_tol': 1e-11, 'device': DEVICE},
       'mecp_conv': {'gap': 1e-7},
       'temperatures': [300.0, 400.0, 500.0]}
spec = W.Spec.from_input(inp)
wf = W.Workflow(spec, tmp, log=False)
R = wf.run()

# --- SI4 --------------------------------------------------------------------
print('SI4 minima')
for role, label in (('low', 'singlet'), ('high', 'triplet')):
    r = R[f'minimum_{role}']
    e_ref, f_ref = ORCA_MIN[label]
    f = np.asarray(r['frequencies_cm1'])
    report(f'{label}: E == ORCA TightOpt', abs(r['energy'] - e_ref) < 2e-7,
           f'{r["energy"] - e_ref:+.1e} Eh')
    report(f'{label}: frequencies == ORCA Freq', np.abs(f - f_ref).max() < 0.5,
           f'max |dnu| {np.abs(f - f_ref).max():.2f} cm-1')
    zpe_ref = 0.5 * sum(f_ref)
    report(f'{label}: ZPE == ORCA', abs(r['zpe_cm1'] - zpe_ref) < 0.5,
           f'{r["zpe_cm1"]:.2f} vs {zpe_ref:.2f} cm-1')
report('reference = triplet (lower E + ZPE)', wf.reference_role() == 'high')
sc = R['scan']
report('scan: lambda 0 / 1 are the two minima',
       abs(sc['e_low'][0] - R['minimum_low']['energy']) < 1e-8
       and abs(sc['e_high'][-1] - R['minimum_high']['energy']) < 1e-8)

# --- MECP -------------------------------------------------------------------
print('MECP in the chain')
x = R['mecp']['coords'] * BOHR


def internal(c):
    r1, r2 = c[1] - c[0], c[2] - c[0]
    return (np.linalg.norm(r1),
            np.degrees(np.arccos(r1 @ r2 / np.linalg.norm(r1) / np.linalg.norm(r2))))


ours, orca = internal(x), internal(ORCA_MECP)
report('MECP == ORCA SurfCrossOpt', abs(ours[0] - orca[0]) < 1e-4
       and abs(ours[1] - orca[1]) < 0.02,
       f'{ours[0]:.5f} A {ours[1]:.3f} deg vs {orca[0]:.5f} A {orca[1]:.3f} deg')

# --- SI5 --------------------------------------------------------------------
print('SI5 crossing-point vibrational data at ORCA\'s MECP')
xo = ORCA_MECP / BOHR
mfs = [wf._scf(st, xo, stability=False) for st in (spec.low, spec.high)]
data, arr = W.crossing_analysis(mfs[0], mfs[1], spec.symbols, xo, wf.masses)
f = np.asarray(data['frequencies_cm1'])
report('transverse frequencies == ORCA SurfCrossNumFreq',
       np.abs(f - ORCA_SEAM['frequencies_cm1']).max() < 1.0,
       f'max |dnu| {np.abs(f - ORCA_SEAM["frequencies_cm1"]).max():.2f} cm-1')
for k, tol in (('redmass_amu', 1e-4), ('grad', 1e-5), ('gradmean', 1e-5)):
    rel = abs(data[k] / ORCA_SEAM[k] - 1)
    report(f'{k} == ORCA', rel < tol, f'rel {rel:.1e}')
report('ORCA\'s MECP is a crossing here too', abs(data['gap_cm1']) < 2.0,
       f'gap {data["gap_cm1"]:.2f} cm-1 (ORCA 1.08)')

# --- SI6 --------------------------------------------------------------------
print('SI6 checkpoints, restart, NAST export')
calls = []
real_run_scf = el.run_scf


def counting(*a, **k):
    calls.append(1)
    return real_run_scf(*a, **k)


el.run_scf = counting
try:
    W.Workflow(W.Spec.from_input(inp), tmp, log=False).run()
    report('rerun: every step from its checkpoint, no SCF', not calls,
           f'{len(calls)} SCF runs')
    with open(os.path.join(tmp, 'kinetics.json')) as f:
        fp_old = json.load(f)['fingerprint']
    inp2 = dict(inp, temperatures=[300.0, 350.0, 400.0, 500.0])
    R2 = W.Workflow(W.Spec.from_input(inp2), tmp, log=False).run()
    with open(os.path.join(tmp, 'kinetics.json')) as f:
        fp_new = json.load(f)['fingerprint']
    report('new temperatures: only the kinetics recomputed',
           not calls and fp_new != fp_old
           and abs(R2['kinetics']['rates'][0]['k_lz'][2] / R['kinetics']['rates'][0]['k_lz'][1] - 1) < 1e-12)
finally:
    el.run_scf = real_run_scf

# an MECP interrupted one step before the end resumes from that point
hist = R['mecp']['history']
wf3 = W.Workflow(W.Spec.from_input(inp), tmp, log=False)
xlast = np.asarray(R['mecp']['coords'])
wf3._progress('mecp', xlast, {'step': len(hist) - 1})
os.remove(os.path.join(tmp, 'mecp.json'))
m3 = wf3.mecp()
report('MECP resumes from its progress file',
       m3['nsteps'] <= 1 and np.abs(np.asarray(m3['coords']) - xlast).max() < 1e-6,
       f'{m3["nsteps"]} steps')

exe = os.environ.get('NAST_EXE')
if exe and os.access(exe, os.X_OK):
    kin = R['kinetics']
    temps = np.asarray(kin['temperatures'])
    res = {}
    for z in (0, 1):
        d = os.path.join(tmp, f'nast{z}')
        os.makedirs(d)
        shutil.copy(os.path.join(tmp, f'nast_zpe{z}.inp'), os.path.join(d, 'in.inp'))
        subprocess.run([exe, 'in.inp'], cwd=d, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        kt = nast_io.read_canonical_rates(os.path.join(d, 'nast.out'))
        rows = [np.argmin(np.abs(kt[:, 0] - t)) for t in temps]
        res[z] = kt[rows]
    ref = np.array([kin['nast_parity']['k_lz'], kin['nast_parity']['k_wc']]).T
    dev = np.abs(res[0][:, 1:] / ref - 1).max()
    report('NAST on the exported input == our NAST-convention k(T)', dev < 1e-6,
           f'worst {dev:.1e}')
    dev = np.abs(res[1][:, 1:] / res[0][:, 1:] - 1).max()
    report('NAST zpe = 1 export == zpe = 0 export', dev < 1e-6, f'worst {dev:.1e}')
else:
    print('  skip NAST: set NAST_EXE to a full-precision NAST build')

print(open(os.path.join(tmp, 'report.txt')).read())
shutil.rmtree(tmp, ignore_errors=True)
print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
