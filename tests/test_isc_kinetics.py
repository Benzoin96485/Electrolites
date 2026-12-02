"""Nonadiabatic statistical theory (`electrolites/isc/kinetics.py`).

Closed forms, needing nothing but NumPy/SciPy:

* the direct count of a few integer-frequency modes equals brute-force
  enumeration, and its Laplace transform the harmonic partition function;
* one mode: the direct count and NAST's ladder agree (they part from two);
* the rotational density integrates to the classical asymmetric-top Q;
* Landau-Zener and weak-coupling probabilities against their physical
  forms, 1 - exp(-2 gamma) and 4 pi^2 H^2 (...)^(2/3) Ai^2(...), and the
  weak-coupling truncation policies;
* P = 1 gives transition-state theory, (kT/h)(Q_X/Q_R) exp(-E0/kT);
* the SOC condensations (SPINKS eqs 1-3) and the NAST input round trip.

Against the NAST program, when ``NAST_EXE`` names a NAST executable built
with full-precision output formats (`docs/SPIN_CROSSING_PLAN.md` §6):
NAST-parity mode on a synthetic system, and -- with ``SPINKS_EXAMPLES``
pointing at SPINKS' ``examples`` directory -- on fac-[Mn(bpy)(CO)3Br].

    python tests/test_isc_kinetics.py
"""
import glob
import itertools
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.special import airy

from electrolites.isc import kinetics as K, nast_io

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.abs(b) > 1e-300
    if np.count_nonzero((a == 0.0) != (b == 0.0)):
        return np.inf
    return float(np.max(np.abs(a[m] - b[m]) / np.abs(b[m]))) if m.any() else 0.0


# --- vibrational densities -------------------------------------------------
print('vibrational density of states')
freqs = [137, 290, 515]
nb = 2000
ref = np.zeros(nb + 1)
for n in itertools.product(*[range(nb // f + 1) for f in freqs]):
    e = sum(k * f for k, f in zip(n, freqs))
    if e <= nb:
        ref[max(e, 1)] += 1.0
d = K.vib_dos(freqs, nb, 1.0, 'count', subdiv=1)
report('count == enumeration (3 modes)', np.array_equal(d, ref),
       f'{int(ref.sum())} levels')
d5 = K.vib_dos(freqs, nb // 5, 5.0, 'count', subdiv=5)
ref5 = np.zeros(nb // 5 + 1)
for e in range(1, nb + 1):
    ref5[math.ceil(e / 5)] += ref[e]
report('count == enumeration, estep 5', np.allclose(d5 * 5.0, ref5))

one = [173.37]   # no k*nu on a bin edge: NAST's ceiling() would round it
report('one mode: count == NAST ladder',
       np.allclose(K.vib_dos(one, 3000, method='count'),
                   K.vib_dos(one, 3000, method='nast')))

beta = 1.0 / (K.KB_HARTK * 300.0 * K.AUTOCM)          # 1 / (kT in cm-1)
nb = 8000
i = np.arange(1, nb + 1)
d = K.vib_dos(freqs, nb, subdiv=1)
q_exact = np.prod(1.0 / (1.0 - np.exp(-beta * np.array(freqs))))
q_bins = np.sum(d[1:] * np.exp(-beta * i)) + 1.0 - math.exp(-beta)
report('Laplace(count) == prod 1/(1-e^-bv)', abs(q_bins / q_exact - 1) < 1e-12,
       f'{q_bins / q_exact - 1:.1e}')
f_many = np.array([34.65, 43.12, 65.94, 81.78, 176.79, 262.75, 461.73,
                   653.79, 1000.07, 1290.43, 1607.28, 2040.71, 3189.66])
d = K.vib_dos(f_many, nb)
q_exact = np.prod(1.0 / (1.0 - np.exp(-beta * f_many)))
q_bins = np.sum(d[1:] * np.exp(-beta * (i - 0.5)))      # bin centres
report('Laplace(count), 13 real modes, subdiv 100',
       abs(q_bins / q_exact - 1) < 1e-3, f'{q_bins / q_exact - 1:.1e}')
q_nast = np.sum(K.vib_dos(f_many, nb, method='nast')[1:] * np.exp(-beta * i))
print(f'       (NAST ladder: Q_vib = {q_nast:.3g} vs harmonic {q_exact:.3g})')

# --- rotational density ----------------------------------------------------
print('rotational density of states')
inert = [612.0, 1530.0, 1977.0]                              # amu bohr^2
rot = K.rot_dos(inert, nb)
kt_au = 1.0 / (beta * K.AUTOCM)
ia = np.prod(np.array(inert) * K.AMUTOAU)
q_rot = 2.0 * math.sqrt(2.0 * math.pi * ia) * kt_au ** 1.5
q_sum = np.sum(rot[1:] * np.exp(-beta * i))
report('Laplace(rot) == classical Q_rot', abs(q_sum / q_rot - 1) < 2e-3,
       f'{q_sum / q_rot - 1:.1e}')

# --- probabilities ---------------------------------------------------------
print('crossing probabilities')
cr = K.Crossing(barrier_eh=4000.0 / K.AUTOCM, soc_cm1=60.0, grad=0.05,
                gradmean=0.02, redmass_amu=12.0)
nb = 9000
binx = math.ceil(cr.threshold_cm1)
h = cr.soc_cm1 / K.AUTOCM
mu = cr.redmass_amu * K.AMUTOAU
e = (np.arange(1, nb + 1) - cr.threshold_cm1) / K.AUTOCM   # above E_X, Eh
p = K.lz_probability(cr, nb)
above = e > 0
gamma = 2 * math.pi * h ** 2 / (cr.grad * np.sqrt(2 * e[above] / mu))
report('P_LZ == 1 - exp(-2 gamma)',
       rel(p[1:][above], 1 - np.exp(-2 * gamma)) < 1e-12
       and not p[1:][~above].any())
pw = K.wc_probability(cr, nb, truncate=None)
arg = -e * (2 * mu * cr.grad ** 2 / cr.gradmean ** 4) ** (1 / 3)
ref = (4 * math.pi ** 2 * h ** 2
       * (2 * mu / (cr.gradmean * cr.grad)) ** (2 / 3) * airy(arg)[0] ** 2)
report('P_WC == 4 pi^2 H^2 (2mu/g dg)^2/3 Ai^2', rel(pw[1:], ref) < 1e-10,
       f'{rel(pw[1:], ref):.1e}')
strong = K.Crossing(**{**cr.__dict__, 'soc_cm1': 900.0})
raw = K.wc_probability(strong, nb, truncate=None)
first = 1 + int(np.nonzero(raw[1:] >= 1.0)[0][0])
zf = K.wc_probability(strong, nb)
nt = K.wc_probability(strong, nb, truncate='nast')
report('WC truncation: SPINKS zeroes from first P>=1',
       not zf[first:].any() and np.array_equal(zf[:first], raw[:first]),
       f'first bin {first}')
report('WC truncation: NAST keeps that bin',
       nt[first] == raw[first] and not nt[first + 1:].any())

# --- transition-state limit ------------------------------------------------
print('rates')
fr = [212.0, 455.0, 640.0, 1033.0, 1460.0, 3050.0]
fx = [198.0, 470.0, 701.0, 1180.0, 3010.0]
nb, e0 = 12000, 3500.0
opt = K.Options(solution=True)
dens = K.Densities(fr, fx, None, None, nb, int(e0), options=opt)
step = np.zeros(nb + 1)
step[int(e0) + 1:] = 1.0
nos = K.number_of_states(step, dens.dos_x, int(e0), above_only=True)
t = 300.0
kt = K.canonical_rate(nos, dens.dos_r, [t])[0]
bt = 1.0 / (K.KB_HARTK * t * K.AUTOCM)
q = lambda f: np.prod(1.0 / (1.0 - np.exp(-bt * np.array(f))))
k_tst = (1.0 / (bt * K.PLANCK_CM1_S)) * q(fx) / q(fr) * math.exp(-bt * e0)
report('P = 1: k(T) == (kT/h) Q_X/Q_R e^-E0/kT', abs(kt / k_tst - 1) < 1e-2,
       f'{kt / k_tst - 1:.1e}')

r = K.rates(fr, fx, None, None,
            K.Crossing(e0 / K.AUTOCM, 40.0, 0.04, 0.015, 10.0), nb, [300, 400],
            options=opt)
report('k(T) finite, increasing with T',
       np.all(np.isfinite(r.kt_lz)) and r.kt_lz[1] > r.kt_lz[0] > 0
       and r.kt_wc[1] > r.kt_wc[0] > 0)
r2 = K.rates(fr, fx, None, None,
             K.Crossing(e0 / K.AUTOCM, 40.0, 0.04, 0.015, 10.0), nb, [300],
             sigma=2.0, options=opt)
report('sigma multiplies k(E) and k(T)',
       abs(r2.kt_lz[0] / r.kt_lz[0] - 2) < 1e-12
       and rel(r2.k_lz[1:], 2 * r.k_lz[1:]) < 1e-12)

# --- SOC representations ---------------------------------------------------
print('SOC representations')
hso = np.array([[3 + 4j, 0.0, 1j]])                         # singlet -> triplet
s = K.soc_representations(hso, [0], [-1, 0, 1])
report('effective / intermediate / channels',
       abs(s['effective'] - math.sqrt(26)) < 1e-12
       and abs(s['intermediate'][0.0] - math.sqrt(26)) < 1e-12
       and [c[:2] for c in s['channels']] == [(0.0, -1.0), (0.0, 1.0)])

# --- NAST input -------------------------------------------------------------
print('NAST input')
tmp = tempfile.mkdtemp(prefix='isc_kin_')
groups = {'keys': {'zpe': 0, 'printmore': True},
          'inputdata': {'freR': list(fr), 'freX': list(fx),
                        'inertR': [1.5, 2.5, 3.5], 'inertX': [1.6, 2.6, 3.6],
                        'enR': 0.0, 'enX': 0.0123456789012345, 'maxn': 3000,
                        'Estep': 1, 'T1': 300, 'T2': 310},
          'probability': {'redmass': 10.0, 'soc': 40.0, 'grad': 0.04,
                          'gradmean': 0.015}}
nast_io.write_input(os.path.join(tmp, 'x.inp'), groups)
back = nast_io.read_input(os.path.join(tmp, 'x.inp'))
report('write_input / read_input round trip',
       back['inputdata']['frer'] == fr and back['keys']['printmore'] is True
       and back['inputdata']['enx'] == 0.0123456789012345)
report('Fortran exponent without E', nast_io.fortran_float('1.25-252') == 1.25e-252)


# --- against NAST -----------------------------------------------------------
def run_nast(exe, groups, workdir):
    os.makedirs(workdir, exist_ok=True)
    nast_io.write_input(os.path.join(workdir, 'in.inp'), groups)
    subprocess.run([exe, 'in.inp'], cwd=workdir, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def compare_with_nast(label, groups, workdir):
    d, p = groups['inputdata'], groups['probability']
    low = {k.lower(): v for k, v in d.items()}
    nb = int(low['maxn'])
    cr = K.Crossing(low['enx'] - low.get('enr', 0.0), p['soc'], p['grad'],
                    p['gradmean'], p['redmass'])
    temps = np.arange(low['t1'], low['t2'] + 0.5, 1.0)
    res = K.rates(low['frer'], low['frex'], low['inertr'], low['inertx'], cr,
                  nb, temps, options=K.Options(vib='nast', parity='nast'))
    tab = lambda f: nast_io.read_table(os.path.join(workdir, f))
    dr, dt = tab('dos_reactant.out'), tab('dos_tp.out')
    pr, kr = tab('energy_probabilities.out'), tab('energy_rates.out')
    kt = nast_io.read_canonical_rates(os.path.join(workdir, 'nast.out'))
    checks = {'rho_R': rel(res.dos_r[1:], dr[:, 3]),
              'rho_X': rel(res.dos_x[1:], dt[:, 3]),
              'P_LZ': rel(res.p_lz[1:], pr[:, 1]),
              'P_WC': rel(res.p_wc[1:], pr[:, 2]),
              'k_LZ(E)': rel(res.k_lz[1:], kr[:, 1]),
              'k_WC(E)': rel(res.k_wc[1:], kr[:, 2]),
              'k_LZ(T)': rel(res.kt_lz, kt[:, 1]),
              'k_WC(T)': rel(res.kt_wc, kt[:, 2])}
    worst = max(checks.values())
    report(f'NAST parity: {label}', worst < 1e-9,
           f'worst {max(checks, key=checks.get)} {worst:.1e}')


exe = os.environ.get('NAST_EXE')
if exe and os.access(exe, os.X_OK):
    print('against NAST')
    run_nast(exe, groups, os.path.join(tmp, 'syn'))
    compare_with_nast('synthetic', groups, os.path.join(tmp, 'syn'))
    ex = os.environ.get('SPINKS_EXAMPLES')
    mn = glob.glob(os.path.join(ex or '', 'Spin_Inversion_Mn_byp_Br_CO3_*',
                                'final_output_and_interoperability_exports',
                                'NAST_zpe0_*.inp'))
    if mn:
        g = nast_io.read_input(mn[0])
        run_nast(exe, g, os.path.join(tmp, 'mn'))
        compare_with_nast('fac-[Mn(bpy)(CO)3Br] (SPINKS)', g,
                          os.path.join(tmp, 'mn'))
    else:
        print('  skip Mn: set SPINKS_EXAMPLES to SPINKS\' examples directory')
else:
    print('  skip NAST parity: set NAST_EXE to a full-precision NAST build')
shutil.rmtree(tmp, ignore_errors=True)

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
