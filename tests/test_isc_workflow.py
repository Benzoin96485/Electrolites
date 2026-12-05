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
  and the ``zpe = 1`` export gives the same rates as the ``zpe = 0`` one;
* SI8 -- isotopologues from the stored Hessians: the parent's own masses
  give KIE = 1; CD2's frequencies obey the Teller-Redlich product rule;
  no SCF runs; in a magnetic field, at B = 0 each triplet component
  crosses through its own (0, M) channel and the rate is their mean;
  refinement: a ``refine_command`` that recomputes the workflow's own SCF
  leaves energies and rates unchanged and runs only the refine and kinetics
  steps; ``refine='nevpt2'`` gives the triplet minimum's CASSCF(2,2) +
  SC-NEVPT2 energy that PySCF gives by hand, and the barrier from it;
  ``refine='caspt2'`` (IPEA 0.25) and ``'fic-nevpt2'`` the FIC-CASPT2 and
  FIC-NEVPT2 energies of :mod:`electrolites.caspt2_gpu` /
  :mod:`electrolites.fic_nevpt2_gpu` on that CASSCF by hand, the FIC run's
  SC-NEVPT2 that of ``refine='nevpt2'`` (GPU only);
  ``refine_active='avas'`` (C 2p labels) one CAS(N, N) at every point and
  state, the fixed-count AVAS + CASSCF + NEVPT2 energy by hand, and
  ``active.avas`` with a threshold is PySCF's AVAS; ``refine_mecp``
  (MP2 through the command route) finds the MP2 MECP on shifted HF
  surfaces: on the MP2 seam, within a few cm-1 of the true MP2 MECP (MP2
  gradients), and crossing, SOC and refine run there; with
  ``refine='caspt2'`` (GPU only) the shifted-surface search closes the
  CASSCF(2,2) + FIC-CASPT2 gap, and CASPT2 by hand at the point it ends
  on gives the same energies of both states;
* the DFT Hessian of a Br compound at level-3 grids: with grid response
  (:func:`electronic.hessian`'s default) it obeys the translational sum
  rule and equals a finite-difference Hessian of the grid-response
  gradients; without it the sum rule breaks on the Br block, and imposing
  the rule brings it close to the finite-difference one.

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
report('the MECP is a minimum on the seam (follow check ran, nothing to follow)',
       m3['candidates'][0]['imaginary_cm1'] == [] and not m3['seam_saddles'])

# a second MECP search from a user guess; the lower crossing is kept
guess = [['C', 0.0, 0.0, 0.5], ['H', 0.0, 0.8, -0.5], ['H', 0.0, -0.8, -0.5]]
inp4 = dict(inp, mecp_guesses=[np.array([r[1:] for r in guess]) / BOHR])
wf4 = W.Workflow(W.Spec.from_input(inp4), tmp, log=False)
m4 = wf4.mecp()
c4 = m4['candidates']
report('mecp_guesses: both searches reach the same crossing',
       len(c4) == 2 and abs(c4[0]['energy'] - c4[1]['energy']) < 1e-8
       and abs(m4['e_low'] - R['mecp']['e_low']) < 1e-8,
       f'{[c["nsteps"] for c in c4]} steps, dE {abs(c4[0]["energy"] - c4[1]["energy"]):.1e}')
x4 = wf4.crossing()
report('crossing reuses the Hessians of the MECP search',
       abs(x4['redmass_amu'] - R['crossing']['redmass_amu']) < 1e-5)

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

# --- SI8: isotopologues, a magnetic field -----------------------------------
print('SI8 isotopologues (from the stored Hessians) and a magnetic field')
# back to inp's checkpoints first: the SI6 checks left the MECP of the
# mecp_guesses run and the kinetics of other temperatures
wf5 = W.Workflow(W.Spec.from_input(inp), tmp, log=False)
wf5.run()
el.run_scf = counting
calls.clear()
try:
    ref = R['kinetics']['reference']
    mref = R[f'minimum_{ref}']
    xr = np.asarray(mref['coords'])
    m0 = el.masses(el.build_mol(wf5.spec.symbols, xr, wf5._state(ref), wf5.spec.method))
    own = wf5.isotopologue({0: float(m0[0])}, label='self')
    report('isotopologue with the parent\'s masses: KIE = 1',
           np.abs(own['kie_lz'] - 1).max() < 1e-12 and np.abs(own['kie_wc'] - 1).max() < 1e-12
           and abs(own['threshold_shift_cm1']) < 1e-9)
    cd2 = wf5.isotopologue({1: 'D', 2: 'D'})
    # Teller-Redlich product rule at the reference minimum (nonlinear):
    # prod nu'/nu = prod_a (m_a/m'_a)^3/2 (M'/M)^3/2 (I'xI'yI'z / IxIyIz)^1/2
    m1 = np.asarray(cd2['masses'])
    f0 = np.sort(np.asarray(mref['frequencies_cm1']))
    f1 = np.sort(np.asarray(cd2['frequencies_r_cm1']))
    lhs = np.prod(f1[f1 > 0] / f0[f0 > 0])
    rhs = (np.prod((m0 / m1) ** 1.5) * (m1.sum() / m0.sum()) ** 1.5
           * np.sqrt(np.prod(seam.principal_moments(xr, m1))
                     / np.prod(seam.principal_moments(xr, m0))))
    report('CD2 frequencies obey the Teller-Redlich product rule',
           abs(lhs / rhs - 1) < 1e-5, f'{lhs:.8f} vs {rhs:.8f}')
    kie = np.asarray(cd2['kie_lz'])
    report('CD2: finite KIE, no SCF',
           np.all(np.isfinite(kie)) and np.all(kie > 0) and not calls,
           f'KIE_LZ {kie[0]:.3f}, KIE_WC {cd2["kie_wc"][0]:.3f} at '
           f'{cd2["temperatures"][0]:g} K; threshold {cd2["threshold_shift_cm1"]:+.1f} cm-1')
    inp5 = dict(inp, field_tesla=[0.0, 5.0])
    R5 = W.Workflow(W.Spec.from_input(inp5), tmp, log=False).run()
    rows = {row['field_t']: row for row in R5['kinetics']['field']}
    # the reference is the triplet: each component M crosses to the
    # singlet through (0, M) alone; at B = 0 its rate is that channel's
    chan = {}
    for row in R5['kinetics']['rates']:
        if row['kind'] == 'channel':
            for c in row['label'].split(', '):
                chan[float(c.split('->')[1])] = np.asarray(row['k_lz'])
    comp0 = rows[0.0]['components']
    dev = max(abs(np.asarray(v)[0] / chan.get(float(m), np.zeros(1))[0] - 1)
              if float(m) in chan else abs(np.asarray(v)[0])
              for m, v in comp0.items())
    k0 = np.mean([np.asarray(v) for v in comp0.values()], axis=0)
    report('B = 0: each triplet component through its own channel; mean',
           not calls and dev < 1e-12
           and np.abs(np.asarray(rows[0.0]['k_lz']) / k0 - 1).max() < 1e-12,
           f'k(B=0) {rows[0.0]["k_lz"][0]:.4e}, k(5 T) {rows[5.0]["k_lz"][0]:.4e} s-1')
finally:
    el.run_scf = real_run_scf

# refine through a command that recomputes the workflow's own SCF (RHF
# singlet, UHF triplet): the refined energies are the workflow's, so the
# rates are too; only the refine and kinetics steps run
print('SI8 refine: the command protocol, then NEVPT2')
cmd_py = os.path.join(tmp, 'scf_point.py')
with open(cmd_py, 'w') as f:
    f.write('import json, sys\n'
            'from pyscf import gto, scf\n'
            'd = json.load(open(sys.argv[1]))\n'
            "mol = gto.M(atom=list(zip(d['symbols'], d['coords_bohr'])), unit='Bohr',\n"
            "            basis=d['basis'], charge=d['charge'], spin=d['spin'], verbose=0)\n"
            "mf = (scf.UHF if d['spin'] else scf.RHF)(mol)\n"
            'mf.conv_tol = 1e-12\n'
            'mf.kernel()\n'
            "json.dump({'energy': mf.e_tot, 'extra': 1}, open(sys.argv[2], 'w'))\n")
inp6 = dict(inp, refine='command',
            refine_command=f'{sys.executable} {cmd_py} {{input}} {{output}}')
el.run_scf = counting
calls.clear()
try:
    R6 = W.Workflow(W.Spec.from_input(inp6), tmp, log=False).run()
finally:
    el.run_scf = real_run_scf
rf = R6['refine']
dmax = max(abs(rf['energies'][p][r] - rf['dft_energies'][p][r])
           for p, roles in W.REFINE_POINTS for r in roles)
k6, k0 = R6['kinetics'], R['kinetics']
dk = np.abs(np.asarray(k6['rates'][0]['k_lz']) / np.asarray(k0['rates'][0]['k_lz']) - 1).max()
report('refine command == the workflow\'s own SCF; rates unchanged',
       not calls and dmax < 1e-8 and dk < 1e-4 and rf['points']['mecp/high']['extra'] == 1
       and k6['barrier_level'] == 'command',
       f'max |dE| {dmax:.1e} Eh, k_LZ rel {dk:.1e}, gap at MECP {rf["mecp_gap_cm1"]:.3f} cm-1')

inp7 = dict(inp, refine='nevpt2')
R7 = W.Workflow(W.Spec.from_input(inp7), tmp, log=False).run()
rf7 = R7['refine']
# the triplet minimum by hand: ROHF, CASSCF(2,2), SC-NEVPT2 (PySCF, CPU)
from pyscf import gto as _gto, scf as _scf, mcscf as _mcscf, mrpt as _mrpt  # noqa: E402
xt = np.asarray(R7['minimum_high']['coords'])
mt = _gto.M(atom=list(zip(wf.spec.symbols, xt)), unit='Bohr', basis='def2-svp', spin=2,
            verbose=0)
mft = _scf.ROHF(mt).run(conv_tol=1e-12)
mct = _mcscf.CASSCF(mft, 2, (2, 0))
mct.conv_tol = 1e-11
mct.kernel()
e_hand = mct.e_tot + _mrpt.NEVPT(mct).kernel()
kin7 = R7['kinetics']
ex = 0.5 * (rf7['energies']['mecp']['low'] + rf7['energies']['mecp']['high'])
er = rf7['energies'][f'minimum_{kin7["reference"]}'][kin7['reference']]
report('NEVPT2 triplet minimum == PySCF by hand; barrier from refined E',
       abs(rf7['energies']['minimum_high']['high'] - e_hand) < 1e-8
       and abs(kin7['barrier_electronic_eh'] - (ex - er)) < 1e-12
       and 'Refined single points' in open(os.path.join(tmp, 'report.txt')).read(),
       f'dE {rf7["energies"]["minimum_high"]["high"] - e_hand:.1e}; NEVPT2 adiabatic gap '
       f'{rf7["adiabatic_gap_cm1"]:.0f} cm-1 (HF {rf7["adiabatic_gap_dft_cm1"]:.0f}), '
       f'MECP gap {rf7["mecp_gap_cm1"]:.0f} cm-1, threshold {kin7["threshold_cm1"]:.0f} '
       f'(HF {R["kinetics"]["threshold_cm1"]:.0f}) cm-1')

# refine='caspt2' / 'fic-nevpt2': the same CASSCF(2,2), then FIC-CASPT2
# (IPEA 0.25 here) or FIC-NEVPT2 -- against the same modules by hand on the
# triplet minimum's CASSCF(2,2) above; the FIC run's SC-NEVPT2 is
# refine='nevpt2''s.  The FIC engine needs a GPU (CuPy) even when the
# workflow runs on the CPU.
try:
    import cupy as _cp
    _cp.cuda.runtime.getDeviceCount()
    _has_gpu = True
except Exception:
    _has_gpu = False
if _has_gpu:
    from electrolites import caspt2_gpu as _c2, fic_nevpt2_gpu as _fn  # noqa: E402
    inp10 = dict(inp, refine='caspt2', refine_options={'caspt2_ipea': 0.25})
    R10 = W.Workflow(W.Spec.from_input(inp10), tmp, log=False).run()
    rf10 = R10['refine']
    p10 = rf10['points']['minimum_high/high']
    pt_ = _c2.CASPT2(mct)
    pt_.verbose = 0
    pt_.ipea = 0.25
    e_c = mct.e_tot + float(pt_.kernel())
    kin10 = R10['kinetics']
    ex = 0.5 * (rf10['energies']['mecp']['low'] + rf10['energies']['mecp']['high'])
    er = rf10['energies'][f'minimum_{kin10["reference"]}'][kin10['reference']]
    report('CASPT2 triplet minimum == caspt2_gpu by hand; barrier',
           abs(p10['energy'] - e_c) < 1e-8 and p10['pt2'] == 'caspt2'
           and p10['ipea'] == 0.25 and 0.8 < p10['reference_weight'] < 1
           and abs(kin10['barrier_electronic_eh'] - (ex - er)) < 1e-12
           and all(v['casscf_converged'] for v in rf10['points'].values()),
           f'dE {p10["energy"] - e_c:.1e}; weight {p10["reference_weight"]:.4f}; '
           f'CASPT2 adiabatic gap {rf10["adiabatic_gap_cm1"]:.0f} cm-1, MECP gap '
           f'{rf10["mecp_gap_cm1"]:.0f} cm-1')
    inp11 = dict(inp, refine='fic-nevpt2')
    R11 = W.Workflow(W.Spec.from_input(inp11), tmp, log=False).run()
    rf11 = R11['refine']
    pf_ = _fn.FICNEVPT2(mct)
    pf_.verbose = 0
    e_f = mct.e_tot + float(pf_.kernel())
    d_sc = max(abs(rf11['points'][k]['e_sc_nevpt2'] - rf7['points'][k]['e_nevpt2'])
               for k in rf7['points'])
    p11 = rf11['points']['minimum_high/high']
    report('FIC-NEVPT2 == by hand; its SC part == refine=nevpt2',
           abs(p11['energy'] - e_f) < 1e-8 and d_sc < 1e-8 and p11['pt2'] == 'fic-nevpt2',
           f'dE {p11["energy"] - e_f:.1e}; SC vs nevpt2 at all points {d_sc:.1e}; '
           f'FIC adiabatic gap {rf11["adiabatic_gap_cm1"]:.0f} cm-1')
    try:
        W.Workflow(W.Spec.from_input(dict(inp, refine='mp2')), tmp, log=False).refine()
        bad = None
    except ValueError as e:
        bad = str(e)
    report('refine: an unknown level is refused', bad is not None and 'caspt2' in bad,
           repr(bad))
else:
    print('  skip refine caspt2 / fic-nevpt2 (no GPU)')

# refine_active='avas' (C 2p here: no metal): one CAS(N, N) at every point
# and for both states, N = the larger AVAS (threshold 0.2) active-electron
# count of the two states' own ROHFs at the MECP; each state's CASSCF starts
# from its own ROHF.  Against fixed-count AVAS + CASSCF + NEVPT2 by hand on
# the triplet minimum's ROHF.  And active.avas with a threshold is PySCF's
# AVAS (openshell_option=3: singly occupied orbitals always active).
inp8 = dict(inp, refine='nevpt2', refine_active='avas', soc_avas_labels=['C 2p'])
R8 = W.Workflow(W.Spec.from_input(inp8), tmp, log=False).run()
rf8 = R8['refine']
from pyscf.mcscf import avas as _avas  # noqa: E402
from electrolites.isc import active as _act  # noqa: E402
xm = np.asarray(R8['mecp']['coords'])
nn = []
for s_ in (0, 2):
    m_ = _gto.M(atom=list(zip(wf.spec.symbols, xm)), unit='Bohr', basis='def2-svp',
                spin=s_, verbose=0)
    f_ = _scf.ROHF(m_).run(conv_tol=1e-12)
    nn.append(_act.avas(m_, f_.mo_coeff, f_.mo_occ, ['C 2p'], threshold=0.2)['nelecas'])
N = max(nn)
n_o, n_v = _act.counts_for(N, N, 2)
sel = _act.avas(mt, mft.mo_coeff, mft.mo_occ, ['C 2p'], n_occ=n_o, n_vir=n_v)
mca = _mcscf.CASSCF(mft, N, ((N + 2) // 2, (N - 2) // 2))
mca.conv_tol = 1e-11
mca.max_cycle_macro = 200
mca.kernel(sel['mo'])
e_hand8 = mca.e_tot + _mrpt.NEVPT(mca).kernel()
cas8 = {tuple(v['cas']) for v in rf8['points'].values()}
# 1e-7: the workflow's CASSCF stops at conv_tol 1e-10 (NEVPT2 moves by ~3e-8)
report('NEVPT2 refine_active=avas: one CAS(N,N) == fixed AVAS by hand',
       abs(rf8['energies']['minimum_high']['high'] - e_hand8) < 1e-7
       and cas8 == {(N, N)}
       and all(v['casscf_converged'] for v in rf8['points'].values()),
       f'CAS({N},{N}) at all points (AVAS counts at the MECP {nn}); dE '
       f'{rf8["energies"]["minimum_high"]["high"] - e_hand8:.1e}; adiabatic gap '
       f'{rf8["adiabatic_gap_cm1"]:.0f} cm-1, MECP gap {rf8["mecp_gap_cm1"]:.0f} cm-1')
ok = True
mr_ = _gto.M(atom=list(zip(wf.spec.symbols, xm)), unit='Bohr', basis='def2-svp', verbose=0)
for f_ in (mft, _scf.RHF(mr_).run(conv_tol=1e-12)):
    for thr in (0.1, 0.2, 0.5):
        nc, ne, mo_p = _avas.kernel(f_, ['C 2p'], threshold=thr, canonicalize=False,
                                    verbose=0, openshell_option=3)
        mine = _act.avas(f_.mol, f_.mo_coeff, f_.mo_occ, ['C 2p'], threshold=thr)
        nco = mine['ncore']
        s_ao = f_.mol.intor('int1e_ovlp')
        ovl = mine['mo'][:, nco:nco + nc].T @ s_ao @ mo_p[:, nco:nco + nc]
        sv = np.linalg.svd(ovl, compute_uv=False)
        ok &= (mine['ncas'], mine['nelecas']) == (nc, ne) and abs(sv.min() - 1) < 1e-8
report('active.avas(threshold) == PySCF AVAS (openshell_option=3)', ok,
       'RHF and ROHF, thresholds 0.1 / 0.2 / 0.5: same CAS, same active space')

# refine_mecp: the MECP at the refine level on shifted HF surfaces, here
# with MP2 single points (RMP2 singlet, UMP2 triplet) through the command
# route, against the true MP2 MECP (PySCF MP2 gradients, mecp.optimize).
# The HF MECP is 3870 cm-1 off the MP2 crossing; the shifted-surface point
# must close the MP2 gap and lie on the MP2 seam within a few cm-1 of its
# minimum; crossing, SOC and refine then run at that point.
print('SI8 refine_mecp: MP2 MECP from shifted HF surfaces')
mp2_py = os.path.join(tmp, 'mp2_point.py')
with open(mp2_py, 'w') as f:
    f.write('import json, sys\n'
            'from pyscf import gto, scf, mp\n'
            'd = json.load(open(sys.argv[1]))\n'
            "mol = gto.M(atom=list(zip(d['symbols'], d['coords_bohr'])), unit='Bohr',\n"
            "            basis=d['basis'], charge=d['charge'], spin=d['spin'], verbose=0)\n"
            "mf = (scf.UHF if d['spin'] else scf.RHF)(mol).run(conv_tol=1e-12)\n"
            "json.dump({'energy': mp.MP2(mf).run().e_tot}, open(sys.argv[2], 'w'))\n")
tmp9 = tempfile.mkdtemp(prefix='isc_wf_mp2_')
for fn in os.listdir(tmp):        # the HF steps up to the MECP from the first run
    if fn.split('.')[0] in ('minimum_low', 'minimum_high', 'scan', 'mecp'):
        shutil.copy(os.path.join(tmp, fn), tmp9)
inp9 = dict(inp, refine='command', refine_mecp=True, refine_mecp_tol_cm1=10.0,
            refine_command=f'{sys.executable} {mp2_py} {{input}} {{output}}')
wf9 = W.Workflow(W.Spec.from_input(inp9), tmp9, log=False)
R9 = wf9.run()
mr9 = R9['mecp_refined']
x9 = np.asarray(wf9._mecp_point()['coords'])
from pyscf import mp as _mp  # noqa: E402
from electrolites.isc import mecp as _M  # noqa: E402


def _mp2_state(spin):
    m0 = _gto.M(atom=list(zip(wf.spec.symbols, x9)), unit='Bohr', basis='def2-svp',
                spin=spin, verbose=0)

    def f(c):
        mol = m0.set_geom_(np.asarray(c), unit='Bohr', inplace=False)
        mf_ = (_scf.UHF if spin else _scf.RHF)(mol).run(conv_tol=1e-12)
        pt = _mp.MP2(mf_).run()
        return float(pt.e_tot), np.asarray(pt.nuc_grad_method().kernel())
    return f


true = _M.optimize(_mp2_state(0), _mp2_state(2), np.asarray(R9['mecp']['coords']),
                   conv={'gap': 1e-7}, log=None)
ex_true = 0.5 * (true.e1 + true.e2)
ex9 = 0.5 * (mr9['e_refined']['low'] + mr9['e_refined']['high'])
dx = np.abs((x9 - x9.mean(0)) - (true.coords - true.coords.mean(0))).max()
it0 = mr9['iterations'][0]
rf9 = R9['refine']
report('MP2 MECP from shifted HF surfaces == true MP2 MECP',
       mr9['converged'] and abs(mr9['gap_refined_cm1']) < 10.0 and true.converged
       and -1.0 < (ex9 - ex_true) * W.AUTOCM < 40.0 and dx < 0.03
       and abs(rf9['energies']['mecp']['low'] - mr9['e_refined']['low']) < 1e-9
       and np.allclose(R9['crossing']['inertia_amu_bohr2'],
                       seam.principal_moments(x9, wf9.masses))
       and 'MECP at the command level' in open(os.path.join(tmp9, 'report.txt')).read(),
       f'{len(mr9["iterations"])} points: MP2 gap {it0["gap_cm1"]:.0f} -> '
       f'{mr9["gap_refined_cm1"]:.1f} cm-1; E_X {(ex9 - ex_true) * W.AUTOCM:.1f} cm-1 above '
       f'the true MP2 MECP, max |dx| {dx:.3f} bohr ({mr9["max_displacement_bohr"]:.3f} from HF)')

# refine_mecp with refine='caspt2': the same shifted-surface search with
# CASSCF(2,2) + FIC-CASPT2 single points (each state on the triplet's
# ROHF orbitals); no CASPT2 gradient exists to locate the true CASPT2
# MECP, so: the CASPT2 gap closes, the point moved from the HF MECP, and
# caspt2_gpu by hand at the final point reproduces both refined energies.
if _has_gpu:
    print('SI8 refine_mecp with refine=caspt2')
    tmp12 = tempfile.mkdtemp(prefix='isc_wf_caspt2_')
    for fn in os.listdir(tmp):
        if fn.split('.')[0] in ('minimum_low', 'minimum_high', 'scan', 'mecp'):
            shutil.copy(os.path.join(tmp, fn), tmp12)
    inp12 = dict(inp, refine='caspt2', refine_mecp=True, refine_mecp_tol_cm1=10.0)
    wf12 = W.Workflow(W.Spec.from_input(inp12), tmp12, log=False)
    mr12 = wf12.mecp_refined()
    x12 = np.asarray(wf12._mecp_point()['coords'])
    mh = _gto.M(atom=list(zip(wf.spec.symbols, x12)), unit='Bohr', basis='def2-svp',
                spin=2, verbose=0)
    mfh = _scf.ROHF(mh).run(conv_tol=1e-12)
    e_hand = {}
    for role, (na_, nb_) in (('low', (1, 1)), ('high', (2, 0))):
        m_ = mh.copy()
        m_.spin = na_ - nb_
        m_.build()
        mf_ = _scf.ROHF(m_)
        mf_.mo_coeff, mf_.mo_occ = mfh.mo_coeff, mfh.mo_occ
        mf_.e_tot, mf_.converged = mfh.e_tot, True
        mc_ = _mcscf.CASSCF(mf_, 2, (na_, nb_))
        mc_.conv_tol = 1e-10
        if role == 'low':           # the M_S = 0 triplet is degenerate here
            mc_.fix_spin_(ss=0)
        mc_.kernel(mfh.mo_coeff)
        pt_ = _c2.CASPT2(mc_)
        pt_.verbose = 0
        e_hand[role] = mc_.e_tot + float(pt_.kernel())
    de = max(abs(e_hand[r] - mr12['e_refined'][r]) for r in e_hand)
    gap_hand = (e_hand['high'] - e_hand['low']) * W.AUTOCM
    it0 = mr12['iterations'][0]
    report('CASPT2 MECP from shifted HF surfaces; CASPT2 by hand there',
           mr12['converged'] and abs(mr12['gap_refined_cm1']) < 10.0
           and abs(gap_hand) < 10.0 and de < 1e-7 and abs(it0['gap_cm1']) > 100
           and mr12['max_displacement_bohr'] > 0.01,
           f'{len(mr12["iterations"])} points: CASPT2 gap {it0["gap_cm1"]:.0f} -> '
           f'{mr12["gap_refined_cm1"]:.1f} cm-1 (by hand {gap_hand:.1f}), max |dE| {de:.1e} '
           f'Eh, {mr12["max_displacement_bohr"]:.3f} bohr from the HF MECP')

# --- DFT Hessian: grid response; the translational sum rule ----------------
print('DFT Hessian with and without grid response (HOBr, B3LYP5/def2-SVP, level-3 grids)')
sym = ['O', 'H', 'Br']
xb = np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0], [-0.43, 1.79, 0.0]]) / BOHR
meth = el.Method(xc='b3lyp5', basis='def2-svp', disp=None, density_fit=True,
                 grids_level=3, conv_tol=1e-12, device=DEVICE)
st = el.State(0)
mf = el.make_scf(el.build_mol(sym, xb, st, meth), st, meth)
mf.small_rho_cutoff = 0.0     # displaced grids = the same points moved
el.run_scf(mf, stability=False)
info, info_raw = {}, {}
h = el.hessian(mf, info=info)
h_raw = el.hessian(mf, grid_response=False, info=info_raw)
h_sum = el.hessian(mf, grid_response=False, sum_rule=True)
gobj = mf.nuc_grad_method()
gobj.grid_response = True
gs = gobj.as_scanner()
hfd = np.zeros_like(h)
for k in range(xb.size):
    col = []
    for s in (1.0, -1.0):
        xx = xb.ravel().copy()
        xx[k] += s * 1e-3
        _, g = gs(mf.mol.set_geom_(xx.reshape(-1, 3), unit='Bohr', inplace=False))
        col.append(el._np(g).ravel())
    hfd[:, k] = (col[0] - col[1]) / 2e-3
hfd = 0.5 * (hfd + hfd.T)
m = el.masses(mf.mol)
nu = lambda hh: seam.harmonic_frequencies(hh, m, xb)
dnu = np.abs(nu(h) - nu(hfd)).max()
report('the grid-response Hessian obeys the sum rule',
       info['translational_violation'] < 1e-6,
       f'{info["translational_violation"]:.1e} Eh/bohr^2')
report('grid-response Hessian == FD of grid-response gradients',
       np.abs(h - hfd).max() < 1e-4 and dnu < 0.1,
       f'max |dH| {np.abs(h - hfd).max():.1e}, max |dnu| {dnu:.3f} cm-1')
report('without grid response the Hessian breaks the sum rule',
       info_raw['translational_violation'] > 1e-2,
       f'{info_raw["translational_violation"]:.2f} Eh/bohr^2 on the Br block, '
       f'max |dnu| {np.abs(nu(h_raw) - nu(hfd)).max():.1f} cm-1')
dnu = np.abs(nu(h_sum) - nu(hfd)).max()
report('without grid response, sum rule imposed ~ FD',
       np.abs(h_sum - hfd).max() < 2e-3 and dnu < 2.0,
       f'max |dH| {np.abs(h_sum - hfd).max():.1e}, max |dnu| {dnu:.2f} cm-1')

try:
    from electrolites.isc import plots
    figs = plots.write_all(tmp)
    report('plots: one file per panel', len(figs) == 5
           and all(os.path.getsize(p) > 1000 for p in figs),
           ', '.join(os.path.basename(p) for p in figs))
except ImportError:
    print('  skip plots: no matplotlib')

print(open(os.path.join(tmp, 'report.txt')).read())
shutil.rmtree(tmp, ignore_errors=True)
print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
