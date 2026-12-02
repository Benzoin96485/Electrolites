"""MECP vibrational analysis (`electrolites/isc/seam.py`).

Model surfaces, NumPy only:

* the effective Hessian is the curvature of E1 along the seam E1 = E2,
  checked by solving for seam points of two quadratic surfaces and
  differencing E1 along them, for a peaked and a sloped crossing;
* with collinear gradients the norm and Lagrangian weights agree; the
  result does not depend on which state is called 1;
* frequencies, reduced mass, gradient gap and mean gradient are invariant
  to a rigid rotation of the whole problem; there are 3N - 7 of them.

Against SPINKS' fac-[Mn(bpy)(CO)3Br] example when ``SPINKS_EXAMPLES`` is
set: its ORCA Hessians and gradients, its weights and constants, give its
NAST input's frequencies, reduced mass and gradients.  On its high-spin-
reference rubredoxin(2-) example SPINKS' frequencies are those of swapped
Hessian weights, and the correctly weighted H_eff moves them by > 10%.

    python tests/test_isc_seam.py
"""
import glob
import os
import sys

import numpy as np

from electrolites.isc import seam

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


rng = np.random.default_rng(7)
nat = 5
dim = 3 * nat
masses = np.array([12.011, 15.999, 1.008, 1.008, 14.007])
coords = rng.normal(scale=1.8, size=(nat, 3))


def sym(a):
    return 0.5 * (a + a.T)


h1 = sym(rng.normal(scale=0.2, size=(dim, dim))) + 0.6 * np.eye(dim)
h2 = sym(rng.normal(scale=0.2, size=(dim, dim))) + 0.4 * np.eye(dim)
u = rng.normal(size=dim)
u /= np.linalg.norm(u)


def seam_curvature(h1, h2, g1, g2, t, eps=5e-4):
    """d^2 E1 / d eps^2 along the seam point x(eps) = eps t + a(eps) n,
    E_k(x) = g_k.x + x H_k x / 2, solved exactly for a."""
    dg, dh = g1 - g2, h1 - h2
    n = dg / np.linalg.norm(dg)

    def e1(s):
        x0 = s * t
        # dg.(x0 + a n) + (x0 + a n) dh (x0 + a n) / 2 = 0, a quadratic in a
        qa = 0.5 * n @ dh @ n
        qb = dg @ n + n @ dh @ x0
        qc = dg @ x0 + 0.5 * x0 @ dh @ x0
        # the small root, in the form free of cancellation
        a = -2 * qc / (qb + np.copysign(np.sqrt(qb * qb - 4 * qa * qc), qb))
        x = x0 + a * n
        return g1 @ x + 0.5 * x @ h1 @ x

    d2 = lambda h: (e1(h) - 2 * e1(0.0) + e1(-h)) / h ** 2
    return (4 * d2(eps / 2) - d2(eps)) / 3          # Richardson, O(eps^4)


for kind, (c1, c2) in (('peaked', (0.05, -0.012)), ('sloped', (0.05, 0.02))):
    g1, g2 = c1 * u, c2 * u
    heff, lam = seam.effective_hessian(h1, h2, g1, g2)
    errs = []
    for _ in range(4):
        t = rng.normal(size=dim)
        t -= (t @ u) * u
        t /= np.linalg.norm(t)
        errs.append(abs(seam_curvature(h1, h2, g1, g2, t) - t @ heff @ t))
    report(f'H_eff == curvature along the seam ({kind})', max(errs) < 1e-9,
           f'{max(errs):.1e}, lam {lam:.3f}')
    hn, _ = seam.effective_hessian(h1, h2, g1, g2, weights='norm')
    report(f'collinear: norm == Lagrangian weights ({kind})',
           np.abs(hn - heff).max() < 1e-12)

# a general point: gradients not collinear
g1 = 0.05 * u + 0.004 * rng.normal(size=dim)
g2 = -0.015 * u + 0.004 * rng.normal(size=dim)
a = seam.analyze(h1, h2, g1, g2, masses, coords)
b = seam.analyze(h2, h1, g2, g1, masses, coords)
report('label symmetry (Lagrangian weights)',
       np.allclose(a.frequencies_cm1, b.frequencies_cm1, rtol=0, atol=1e-8)
       and abs(a.redmass_amu - b.redmass_amu) < 1e-10
       and abs(a.gradmean - b.gradmean) < 1e-14)
n_modes = a.frequencies_cm1.size + a.imaginary_cm1.size
report('3N - 7 transverse modes', n_modes == dim - 7, f'{n_modes}')

# rigid rotation of everything
q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
rot = np.kron(np.eye(nat), q)
c = seam.analyze(rot @ h1 @ rot.T, rot @ h2 @ rot.T, rot @ g1, rot @ g2,
                 masses, coords @ q.T)
report('invariant to a rigid rotation',
       np.allclose(np.sort(a.all_frequencies_cm1),
                   np.sort(c.all_frequencies_cm1), rtol=0, atol=1e-7)
       and abs(a.redmass_amu - c.redmass_amu) < 1e-10
       and abs(a.grad - c.grad) < 1e-14)
inert = seam.principal_moments(coords, masses)
report('principal moments invariant',
       np.allclose(inert, seam.principal_moments(coords @ q.T, masses)))

# --- SPINKS' Mn example ------------------------------------------------------
ex = os.environ.get('SPINKS_EXAMPLES')
mn = glob.glob(os.path.join(ex or '', 'Spin_Inversion_Mn_byp_Br_CO3_*'))
if mn:
    from electrolites.isc import nast_io, orca_io
    from pyscf.data import elements
    d = mn[0]
    one = lambda pat: glob.glob(os.path.join(d, pat))[0]
    # the main (singlet) run's .hess is the singlet Hessian, other_main's the
    # triplet's (their .hess energies are the Engrad singlet / triplet ones)
    h_ls = orca_io.read_hess(one('Frequencies/*_Freq_MECP_main_other.hess'))
    h_hs = orca_io.read_hess(one('Frequencies/*_Freq_MECP_other_main.hess'))
    g_ls = orca_io.read_engrad(one('Engrad/*_Engrad_singlet.engrad'))
    g_hs = orca_io.read_engrad(one('Engrad/*_Engrad_triplet.engrad'))
    ref = nast_io.read_input(one('final_output_and_interoperability_exports/'
                                 'NAST_zpe0_*.inp'))
    # SPINKS' masses (standard atomic weights, = PySCF's), not the .hess's
    m = np.array([elements.MASSES[elements.charge(s)] for s in h_ls['symbols']])
    r = seam.analyze(h_ls['hessian'], h_hs['hessian'], g_ls['gradient'],
                     g_hs['gradient'], m, h_ls['coords'], weights='norm',
                     freq_conv=5140.48)
    fx = np.array(ref['inputdata']['frex'], dtype=float)
    p = ref['probability']
    dev = np.max(np.abs(r.frequencies_cm1 - fx) / fx) \
        if r.frequencies_cm1.size == fx.size else np.inf
    report('Mn: 76 transverse frequencies == SPINKS', dev < 2e-7,
           f'max rel {dev:.1e}; dropped imaginary {r.imaginary_cm1.round(2)}')
    report('Mn: reduced mass == SPINKS',
           abs(r.redmass_amu / p['redmass'] - 1) < 1e-12, f'{r.redmass_amu:.12f}')
    report('Mn: |dg|, g_bar == SPINKS',
           abs(r.grad / p['grad'] - 1) < 1e-12
           and abs(r.gradmean / p['gradmean'] - 1) < 1e-12)
    lag = seam.analyze(h_ls['hessian'], h_hs['hessian'], g_ls['gradient'],
                       g_hs['gradient'], m, h_ls['coords'])
    print(f'       (Lagrangian weights: lam {lag.lam:.4f} vs norm {r.lam:.4f}; '
          f'frequencies move by up to '
          f'{np.max(np.abs(lag.frequencies_cm1 - r.frequencies_cm1)):.2f} cm-1)')
    # A high-spin reference: SPINKS weights the *reference* state's Hessian
    # by |g_HS|, right only when the reference is low-spin.  Its quintet-
    # reference rubredoxin(2-) triplet/quintet frequencies come from
    # (|g_HS| H_HS + |g_LS| H_LS) / (|g_LS| + |g_HS|), not from H_eff.
    rb = glob.glob(os.path.join(ex, 'Spin_Inversion_Rubredoxin_minus2_triplet_quintet'))
    if rb:
        d = rb[0]
        h_q = orca_io.read_hess(one('Frequencies/*_Freq_MECP_main_other.hess'))
        h_t = orca_io.read_hess(one('Frequencies/*_Freq_MECP_other_main.hess'))
        g_t = orca_io.read_engrad(one('Engrad/*_Engrad_triplet.engrad'))['gradient']
        g_q = orca_io.read_engrad(one('Engrad/*_Engrad_quintet.engrad'))['gradient']
        ref = nast_io.read_input(one('final_output_and_interoperability_exports/'
                                     'NAST_zpe0_*.inp'))
        fx = np.array(ref['inputdata']['frex'], dtype=float)
        m = np.array([elements.MASSES[elements.charge(s)] for s in h_q['symbols']])
        a, b = np.linalg.norm(g_t), np.linalg.norm(g_q)
        swapped = (b * h_q['hessian'] + a * h_t['hessian']) / (a + b)
        kw = dict(masses=m, coords_bohr=h_q['coords'], freq_conv=5140.48)
        rs = seam.analyze(h_t['hessian'], h_q['hessian'], g_t, g_q,
                          heff=swapped, **kw)
        rn = seam.analyze(h_t['hessian'], h_q['hessian'], g_t, g_q,
                          weights='norm', **kw)
        same = lambda r: (r.frequencies_cm1.size == fx.size and
                          np.max(np.abs(r.frequencies_cm1 - fx) / fx))
        report('HS reference: SPINKS = swapped weights', same(rs) < 2e-7,
               f'{same(rs):.1e}')
        report('HS reference: correct H_eff differs', same(rn) > 0.1,
               f'lowest {rn.frequencies_cm1[:2].round(1)} vs SPINKS {fx[:2]}')
else:
    print('  skip SPINKS Mn: set SPINKS_EXAMPLES to SPINKS\' examples directory')

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
