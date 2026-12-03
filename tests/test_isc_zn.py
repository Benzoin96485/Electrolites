"""Zhu-Nakamura probabilities (`electrolites/isc/zhu_nakamura.py`).

* B(x) and the Stokes phase at their limits;
* the linear model of a crossing (the MECP's |dg|, gbar): its adiabatic
  a^2, b^2 are NAST's diabatic ones (what LZ and WC use);
* turning points of the linear model in closed form and the
  Gauss-Legendre phase integrals against the grid search and adaptive
  quadrature;
* the coupled-channel reference (renormalized Numerov) for the sloped
  linear model: in weak coupling it is the weak-coupling (first-order)
  formula; ZN against it in weak, intermediate and strong coupling --
  within a few per cent above the crossing and deep below it at every
  coupling, within 25 % everywhere from a^2 ~ 4 down; in weak coupling
  NAST's sloped formulas fall up to ~2.7x short a little below the
  crossing (b^2 between -15 and -0.5; printed, not asserted);
* peaked crossing in weak coupling: ZN equals WC (first order) below and
  above the crossing;
* the kinetics: ``Crossing.kind`` adds k_ZN, which for a weakly coupled
  peaked crossing is k_WC; an uphill crossing's product level
  (``Crossing.floor_cm1``) zeroes every probability below it;
* very weak coupling (the CH2 HF crossing, a^2 ~ 1e6): WC is exact, the
  sloped ZN formulas are not (printed);
* against NAST (``NAST_EXE``, ``zn = .true.``): the sloped example of the
  NAST manual (thiophosgene, 4500 bins), bin by bin with NAST's Simpson
  rule and its Stokes phase (see :func:`zhu_nakamura.stokes_phase`).

    python tests/test_isc_zn.py
"""
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.special import airy

from electrolites.isc import kinetics as K, nast_io
from electrolites.isc import zhu_nakamura as Z

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:58s} {detail}', flush=True)


def wc(g, gm, soc, mu, rel_cm1):
    cr = K.Crossing(barrier_eh=0.0, soc_cm1=soc, grad=g, gradmean=gm, redmass_amu=mu)
    aa = K._diabatic(cr, 1, 1.0)[0]
    bb = np.asarray(rel_cm1) / K.AUTOCM * g / (2.0 * soc / K.AUTOCM * gm)
    return math.pi ** 2 * aa ** (-2.0 / 3.0) * airy(-bb * aa ** (-1.0 / 3.0))[0] ** 2, aa, bb


print('limits')
report('B(x): 2 pi x as x -> 0, 1 as x -> inf',
       abs(Z.bfunc(1e-6) / (2 * math.pi * 1e-6) - 1) < 1e-4 and abs(Z.bfunc(1e4) - 1) < 1e-4,
       f'B(1e-6)/(2 pi 1e-6) {Z.bfunc(1e-6) / (2 * math.pi * 1e-6):.6f}, B(1e4) {Z.bfunc(1e4):.6f}')
report('Stokes phase: pi/4 at delta -> 0, 0 at delta -> inf',
       abs(Z.stokes_phase(1e-9) - math.pi / 4) < 1e-6 and abs(Z.stokes_phase(1e3)) < 1e-3,
       f'{Z.stokes_phase(1e-9):.8f}, {Z.stokes_phase(1e3):.2e}')

print('linear model')
ok, det = True, []
for kind, g, gm in (('sloped', 0.02, 0.01), ('peaked', 0.03, 0.01)):
    for soc in (20.0, 300.0):
        m = Z.linear_model(g, gm, kind, soc, 20.0, (-1000, 1000))
        _, aa, _ = wc(g, gm, soc, 20.0, [0.0])
        rel = np.array([-500.0, -10.0, 0.0, 30.0, 700.0])
        bb_d = wc(g, gm, soc, 20.0, rel)[2]
        f = m._bb_sloped if kind == 'sloped' else m._bb_peaked
        bb_a = np.array([f(e / K.AUTOCM) for e in rel])
        da, db = abs(m.aa / aa - 1), np.abs(bb_a - bb_d).max()
        ok &= da < 1e-7 and db < 1e-6 * max(1.0, np.abs(bb_d).max())
        det.append(f'{kind[0]}{soc:g}: {da:.0e}/{db:.0e}')
report('adiabatic a^2, b^2 == diabatic (NAST LZ/WC) ones', ok, ', '.join(det))
ok, det = True, []
for kind, g, gm in (('sloped', 0.02, 0.01), ('peaked', 0.03, 0.01)):
    for soc in (20.0, 300.0):
        rel = np.array([-2000.0, -300.0, -40.0, -5.0, 5.0, 40.0, 300.0, 2000.0])
        mg = Z.linear_model(g, gm, kind, soc, 20.0, (-2000, 2000), quadrature='gauss')
        mq = Z.linear_model(g, gm, kind, soc, 20.0, (-2000, 2000), quadrature='quad')
        mq.levels = None                      # grid search for the turning points
        pg, pq = mg.probability(rel / K.AUTOCM), mq.probability(rel / K.AUTOCM)
        d = np.abs(pg / pq - 1).max()
        ok &= d < 1e-5
        det.append(f'{d:.0e}')
report('closed-form turning points + Gauss == grid + adaptive quad', ok,
       'max rel ' + ', '.join(det))

print('sloped linear model against the coupled-channel equations (|dg| 0.02, gbar 0.01, '
      'mu 20 amu)')
rel = np.array([-1500, -500, -300, -200, -100, -50, -20, 0, 20, 50, 100, 300, 1000.0])
t = time.time()
ex = {soc: Z.coupled_channel_sloped(0.02, 0.01, soc, 20.0, rel) for soc in (20.0, 100.0, 300.0)}
print(f'  ({time.time() - t:.1f} s)')
for soc in (20.0, 100.0, 300.0):
    m = Z.linear_model(0.02, 0.01, 'sloped', soc, 20.0, (-1500, 1500))
    pz = m.probability(rel / K.AUTOCM)
    pw, aa, bb = wc(0.02, 0.01, soc, 20.0, rel)
    pe = ex[soc]
    print(f'  SOC {soc:g} cm-1, a^2 {aa:.3g}:  E-E_X ' + ' '.join(f'{r:8.0f}' for r in rel))
    print('    exact            ' + ' '.join(f'{v:8.1e}' for v in pe))
    print('    ZN / exact       ' + ' '.join(f'{v:8.3f}' for v in pz / pe))
    print('    WC / exact       ' + ' '.join(f'{v:8.3f}' for v in pw / pe))
    above = rel > 0
    if soc == 20.0:
        live = pe > 1e-9          # the first-order limit: WC is exact up to O(P)
        report('weak coupling: coupled-channel == WC (first order)',
               np.abs(pw[live] / pe[live] - 1).max() < 0.04,
               f'max |WC/exact - 1| {np.abs(pw[live] / pe[live] - 1).max():.3f} '
               f'(P <= {pe.max():.2f})')
        sel = above | (rel == -500)
        report('weak coupling: ZN == exact above the crossing and deep below',
               np.abs(pz[sel] / pe[sel] - 1).max() < 0.17,
               f'max |ZN/exact - 1| {np.abs(pz[sel] / pe[sel] - 1).max():.3f}; just below '
               f'(b^2 -15..-0.5) ZN/exact down to {np.min(pz[(rel < 0) & (rel > -400)] / pe[(rel < 0) & (rel > -400)]):.2f}')
    else:
        live = pe > 1e-9
        r = pz[live] / pe[live]
        report(f'SOC {soc:g} (a^2 {aa:.2g}): ZN within 25 % of exact; WC is not',
               np.abs(r - 1).max() < 0.25 and np.abs(pw[live] / pe[live] - 1).max() > 0.3,
               f'ZN/exact {r.min():.3f}..{r.max():.3f}, WC/exact '
               f'{(pw[live] / pe[live]).min():.2f}..{(pw[live] / pe[live]).max():.2f}')

print('very weak coupling: the CH2 HF/def2-SVP crossing (|dg| 0.0732, gbar 0.0797, mu 1.13 amu, '
      'SOC 11.2 cm-1)')
rel = np.array([-6000, -2000, -500, -50, 0, 50, 1000.0])
pe = Z.coupled_channel_sloped(0.073191, 0.079657, 11.194, 1.1294, rel)
m = Z.linear_model(0.073191, 0.079657, 'sloped', 11.194, 1.1294, (-6000, 1000))
pz = m.probability(rel / K.AUTOCM)
pw, aa, _ = wc(0.073191, 0.079657, 11.194, 1.1294, rel)
report('WC == exact (2 %); NAST\'s sloped ZN is not (printed)', np.abs(pw / pe - 1).max() < 0.02,
       f'a^2 {aa:.3g}; WC/exact {(pw / pe).min():.4f}..{(pw / pe).max():.4f}; ZN/exact '
       + ' '.join(f'{e:+.0f}:{v:.3f}' for e, v in zip(rel, pz / pe)))

print('peaked linear model, weak coupling (|dg| 0.03, gbar 0.01, SOC 20 cm-1)')
rel = np.array([-1000, -300, -100, -30, -10, 0, 10, 30, 100, 300, 1000.0])
m = Z.linear_model(0.03, 0.01, 'peaked', 20.0, 20.0, (-1000, 1000))
pz = m.probability(rel / K.AUTOCM)
pw, aa, _ = wc(0.03, 0.01, 20.0, 20.0, rel)
r = pz / pw
report('ZN == WC below and above the crossing (to 15 %)', np.abs(r - 1).max() < 0.15,
       f'a^2 {aa:.3g}; ZN/WC ' + ' '.join(f'{e:+.0f}:{v:.3f}' for e, v in zip(rel, r)))

print('kinetics')
fr = [600.0, 900.0, 1300.0, 1700.0, 3000.0, 3100.0]
fx = [550.0, 850.0, 1250.0, 1650.0, 2950.0]
inr, inx = [5.0, 9.0, 12.0], [5.5, 9.5, 12.5]
cr = K.Crossing(barrier_eh=3000.0 / K.AUTOCM, soc_cm1=20.0, grad=0.03, gradmean=0.01,
                redmass_amu=20.0, kind='peaked')
t = time.time()
dens = K.Densities(fr, fx, inr, inx, 9000, cr.threshold_bin)
res = dens.rates(cr, [200.0, 300.0, 500.0])
dt = time.time() - t
r = res.kt_zn / res.kt_wc
res0 = dens.rates(K.Crossing(**{**cr.__dict__, 'kind': None}), [300.0])
report('weakly coupled peaked crossing: k_ZN(T) == k_WC(T)',
       np.abs(r - 1).max() < 0.03 and res0.p_zn is None and res0.kt_zn is None,
       f'k_ZN/k_WC {np.round(r, 4)} at 200/300/500 K; k_LZ/k_WC '
       f'{np.round(res.kt_lz / res.kt_wc, 3)}; {dt:.1f} s for 9000 bins')

crf = K.Crossing(**{**cr.__dict__, 'floor_cm1': 3500.0})   # uphill, above the threshold
rf = dens.rates(crf, [300.0])
k = 3500
same = all(np.array_equal(getattr(rf, a)[k:], getattr(res, a)[k:]) for a in ('p_lz', 'p_wc', 'p_zn'))
zero = all(not getattr(rf, a)[:k].any() for a in ('p_lz', 'p_wc', 'p_zn'))
dens_off = K.Densities(fr, fx, inr, inx, 9000, cr.threshold_bin, options=K.Options(floor=False))
roff = dens_off.rates(crf, [300.0])
report('product level (uphill): every P zero below it, unchanged above',
       same and zero and rf.kt_wc[0] < roff.kt_wc[0] and rf.kt_zn[0] < roff.kt_zn[0]
       and np.allclose(roff.kt_wc, res.kt_wc[[1]]),
       f'k_WC(300 K) {roff.kt_wc[0]:.3e} -> {rf.kt_wc[0]:.3e}, k_ZN {roff.kt_zn[0]:.3e} -> '
       f'{rf.kt_zn[0]:.3e}, k_LZ {roff.kt_lz[0]:.3e} -> {rf.kt_lz[0]:.3e} s-1')

exe = os.environ.get('NAST_EXE')
if exe and os.path.exists(exe):
    print('NAST (zn = .true.): the manual\'s sloped example (thiophosgene T1 -> S0)')
    hs = (0.025062, -0.025452, 0.0283647, -0.001514, 0.000016)
    ls = (-4.847727, 14.218237, -15.528009, 7.61989931, -1.43837683)
    lim, soc, mu, maxn = (0.0, 0.9), 189.0, 14.6302, 4500
    groups = {'keys': {'zpe': 0, 'printmore': True, 'zn': True},
              'inputdata': {'freR': [300.0, 500.0, 800.0, 1200.0, 1600.0],
                            'freX': [320.0, 520.0, 820.0, 1250.0],
                            'inertR': [1.5, 2.5, 3.5], 'inertX': [1.6, 2.6, 3.6],
                            'enR': 0.0, 'enX': 0.008, 'maxn': maxn, 'Estep': 1,
                            'T1': 300, 'T2': 310},
              'probability': {'redmass': mu, 'soc': soc, 'grad': 0.1, 'gradmean': 0.05},
              'polynomials': {'hs4': hs[0], 'hs3': hs[1], 'hs2': hs[2], 'hs1': hs[3],
                              'hs0': hs[4], 'ls4': ls[0], 'ls3': ls[1], 'ls2': ls[2],
                              'ls1': ls[3], 'ls0': ls[4], 'limitL': lim[0],
                              'limitR': lim[1], 'upper': True}}
    wd = tempfile.mkdtemp(prefix='isc_zn_')
    nast_io.write_input(os.path.join(wd, 'in.inp'), groups)
    t = time.time()
    subprocess.run([exe, 'in.inp'], cwd=wd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    p_nast = nast_io.read_table(os.path.join(wd, 'energy_probabilities.out'))[:, 3]
    tn = time.time() - t
    p, m = Z.nast_probability(hs, ls, lim[0], lim[1], soc, mu, maxn, quadrature='simpson',
                              nast_cgamma=True)
    d = np.abs(p[1:] - p_nast)
    report('every bin == NAST (its Simpson rule and Stokes phase)', d.max() < 1e-7,
           f'max |dP| {d.max():.1e}; regimes at bins {m.bins}; NAST {tn:.0f} s')
    p2, _ = Z.nast_probability(hs, ls, lim[0], lim[1], soc, mu, maxn, quadrature='quad')
    lo, hi = m.bins
    d2 = np.abs(p2[1:] - p_nast)
    report('the correct Stokes phase changes only b^2 > 0', d2[:m.bins[0] - 1].max() < 1e-6,
           f'below E_1(R_0) max |dP| {d2[:lo - 1].max():.1e}; above the gap middle up to '
           f'{d2[hi:].max():.2e}')
else:
    print('NAST_EXE not set: NAST comparison skipped')

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
