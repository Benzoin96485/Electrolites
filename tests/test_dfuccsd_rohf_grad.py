"""Density-fitted ROHF-CCSD and ROHF-CCSD(T) analytic nuclear gradients on
the GPU (``electrolites.dfuccsd_grad`` on item 7's semicanonical ROHF
reference; roadmap M2 correlation track item 10, plan row E04, ROHF part).

The reference is item 7's: [doubly | singly | virtual] ROHF orbitals, the
lowest ``frozen`` of them frozen, the active occupied and the virtual
blocks of each spin semicanonical, the f_ov terms of a non-HF reference
kept (ROHF-CCSD(T) of Watts, Gauss and Bartlett). The checks:

1. **(T) Lagrangian with f_ov.** ``dfuccsd_t_grad.lagrangian`` on the ROHF
   amplitudes and Fock matrices (their ov blocks are not zero) against
   PySCF's formulas in numpy (``_uccsd_t_ref``) on the same fitted
   integrals: NH2 (6-31G, frozen 1s) with default slabs and with blocks
   of one, CH2 triplet (cc-pVDZ).
2. **Λ against PySCF.** The CCSD λ against ``uccsd_lambda.kernel`` and the
   CCSD(T) λ against ``uccsd_t_lambda.kernel``, on the same semicanonical
   orbitals, RI basis and Fock matrices (NH2, CH2).
3. **Gradient against finite differences** of E_corr (+ E(T)) with the
   displaced ROHFs converged to max |g| < 1e-10 (Richardson, 4e-3/2e-3
   Bohr), held to 1e-8; the total against the FD of E_ROHF + E_corr
   (+ E(T)) within the ROHF energy's own FD floor. NH2 (cc-pVDZ, exact
   ROHF, all electrons, CCSD(T)), CH2 triplet (cc-pVDZ, DF-ROHF, frozen 1s,
   CCSD and CCSD(T); its in-plane SOMO couples to the frozen 1s, which
   NH2's out-of-plane SOMO cannot); full mode adds [Fe(H2O)6]3+ (S = 5/2,
   def2-SVP, DF-ROHF, frozen core, CCSD(T)). Also E_c rebuilt from the
   densities, translational invariance, and the stationarity of the
   Lagrangian in every ROHF rotation (redundant and non-redundant).
4. **Closed-shell limit.** An ROHF holding converged RHF orbitals gives
   item 6's DF-RCCSD(T) gradient.

    python tests/test_dfuccsd_rohf_grad.py [quick]   # quick: no [Fe(H2O)6]3+
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, df
from pyscf import scf as hscf
from pyscf.cc import dfuccsd as hdfuccsd
from pyscf.cc import uccsd_lambda, uccsd_t_lambda
from pyscf.data.elements import chemcore

from electrolites import dfuccsd_t_grad, dfuccsd_grad
from electrolites.dfuccsd import DFUCCSD
from electrolites.eom_gpu import _on_pool
from _uccsd_t_ref import ref

fails = []
QUICK = 'quick' in sys.argv[1:]
BOHR = 0.52917721092
E = np.einsum


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:58s} {detail}', flush=True)


def distorted(atoms, amp=0.05, seed=7):
    atoms = [[s, list(c)] for s, c in atoms]
    rng = np.random.default_rng(seed)
    for a in atoms:
        a[1] = list(np.asarray(a[1]) + rng.uniform(-amp, amp, 3))
    return atoms


def hexaaqua(metal='Fe', r=2.0, roh=0.97, hoh=105.):
    th = np.radians(hoh / 2)
    atoms = [[metal, [0., 0., 0.]]]
    for u, v in ((0, 1), (1, 2), (2, 0)):
        for sgn in (1, -1):
            o = np.zeros(3)
            o[u] = sgn * r
            atoms.append(['O', list(o)])
            for s2 in (1, -1):
                h = o.copy()
                h[u] += sgn * roh * np.cos(th)
                h[v] += s2 * roh * np.sin(th)
                atoms.append(['H', list(h)])
    return atoms


NH2 = distorted([['N', [0., 0., 0.]], ['H', [0., 0.80, 0.62]],
                 ['H', [0., -0.80, 0.62]]])
CH2 = distorted([['C', [0., 0., 0.]], ['H', [0., 0.99, 0.62]],
                 ['H', [0., -0.99, 0.62]]])
WATER = distorted([['O', [0., 0., 0.117]], ['H', [0., 0.757, -0.467]],
                   ['H', [0., -0.757, -0.467]]])
FEAQ = distorted(hexaaqua(), amp=0.03)


def host_rohf(mol, jk=None, dm0=None, gtol=1e-10):
    """PySCF ROHF to max |g| < gtol, from a converged UHF density unless
    dm0 is given (item 3's recipe)."""
    def build(cls):
        m = cls(mol)
        if jk:
            m = m.density_fit(auxbasis=jk)
        return m
    if dm0 is None:
        u = build(hscf.UHF)
        u.conv_tol, u.max_cycle = 1e-9, 300
        u.kernel()
        dm0 = u.make_rdm1()
    mf = build(hscf.ROHF)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-11, 300
    mf.kernel(dm0=dm0)
    if not mf.converged:
        mf = mf.newton()
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-11, 100
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    g = abs(mf.get_grad(mf.mo_coeff, mf.mo_occ)).max()
    if g > gtol:
        raise RuntimeError(f'host ROHF not converged (max |g| {g:.1e})')
    return mf


def gpu_cc(mf, frozen):
    mc = DFUCCSD(mf.to_gpu(), frozen=frozen or None)
    mc.conv_tol, mc.conv_tol_normt = 1e-13, 1e-11
    mc.max_cycle = 300
    mc.verbose = 0
    mc.kernel()
    assert mc.converged
    return mc


def setup(atoms, basis, spin, charge=0, jk=None, frozen=0):
    mol = gto.M(atom=atoms, basis=basis, spin=spin, charge=charge,
                verbose=0)
    if frozen == -1:
        frozen = chemcore(mol)
    return mol, host_rohf(mol, jk), frozen


def host_cc(mol, mf, mc, frozen):
    """PySCF DF-UCCSD on the GPU's semicanonical orbitals, RI basis and
    Fock matrices (with their ov blocks)."""
    r = hdfuccsd.UCCSD(hscf.addons.convert_to_uhf(mf), frozen=frozen or None,
                       mo_coeff=mc.mo_coeff, mo_occ=mc.mo_occ)
    r.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    r.verbose = 0
    eris = r.ao2mo()
    ge = mc.ao2mo()
    fa, fb = cp.asnumpy(ge.focka), cp.asnumpy(ge.fockb)
    eris.focka, eris.fockb = fa, fb
    eris.fock = (fa, fb)
    eris.mo_energy = (fa.diagonal(), fb.diagonal())
    return r, eris


# ------------------------------------------------------------------ 1
print('1. (T) Lagrangian with f_ov against PySCF\'s formulas')


def pieces_check(label, atoms, basis, spin, frozen=0, blocks=()):
    mol, mf, frozen = setup(atoms, basis, spin, frozen=frozen)
    mc = gpu_cc(mf, frozen)
    et7 = mc.ccsd_t()
    eris = mc.ao2mo()
    ints = eris.ints
    Ca = mc._active()
    no = ints.nocc
    fa, fb = cp.asnumpy(eris.focka), cp.asnumpy(eris.fockb)
    fov = max(abs(fa[:no[0], no[0]:]).max(), abs(fb[:no[1], no[1]:]).max())
    cf = [ints.ri.fit(ints.ri.raw(Ca[s], Ca[s]))[1] for s in (0, 1)]
    c = [(cf[s][:no[s], no[s]:], cf[s][no[s]:, no[s]:]) for s in (0, 1)]
    B = {}
    for nm in ('ovvv', 'ovVV', 'OVvv', 'OVVV'):
        s1, s2 = int(nm[0].isupper()), int(nm[2].isupper())
        B[nm] = cp.asnumpy(ints.ovvv(s1, s2, 0, no[s1]))
    for nm in ('ovoo', 'ovOO', 'OVoo', 'OVOO', 'ovov', 'ovOV', 'OVOV'):
        B[nm] = cp.asnumpy(ints.block(nm))
    r = ref(tuple(np.asarray(x) for x in mc.t1),
            tuple(np.asarray(x) for x in mc.t2), B, fa, fb)
    cn = [(cp.asnumpy(x), cp.asnumpy(y)) for x, y in c]
    h = [E('iafb,fbP->iaP', r['dovvv'][s], cn[s][1]) for s in (0, 1)]
    u = [E('iafb,iaP->fbP', r['dovvv'][s], cn[s][0]) for s in (0, 1)]
    h[0] += E('iaFB,FBP->iaP', r['dovVV'], cn[1][1])
    u[1] += E('iaFB,iaP->FBP', r['dovVV'], cn[0][0])
    h[1] += E('IAfb,fbP->IAP', r['dOVvv'], cn[0][1])
    u[0] += E('IAfb,IAP->fbP', r['dOVvv'], cn[1][0])
    for nb, ni, na in ((None, None, None),) + tuple(blocks):
        out = _on_pool(dfuccsd_t_grad.lagrangian)(
            eris, mc.t1, mc.t2, c=c, keep=True, nb=nb, ni=ni, na=na)
        tag = 'default slabs' if nb is None else f'blocks {nb}/{ni}/{na}'
        de = max(abs(out['e_parts'][k] - r['e_parts'][k])
                 for k in r['e_parts'])
        report(f'{label}, {tag}: E(T) per spin case', de < 1e-14,
               f'{de:.1e} (vs energy kernel {out["e_t"] - et7:.1e}; '
               f'max |f_ov| {fov:.1e})')
        pairs = [('l1', out['l1_src'][s], r['l1'][s]) for s in (0, 1)]
        pairs += [('l2', out['l2_src'][k], r['l2'][k]) for k in range(3)]
        for key in ('goo', 'gvv', 'gvo', 'dovov', 'dooov', 'dovvv'):
            pairs += [(key, out[key][s], r[key][s]) for s in (0, 1)]
        for key in ('dovOV', 'dooOV', 'dOOov', 'dovVV', 'dOVvv'):
            pairs.append((key, out[key], r[key]))
        pairs += [('h', out['h'][s], h[s]) for s in (0, 1)]
        pairs += [('u', out['u'][s], u[s]) for s in (0, 1)]
        worst, wk = 0., ''
        for key, a, b in pairs:
            d = abs(cp.asnumpy(a) - b).max() / max(abs(b).max(), 1e-300)
            if d > worst:
                worst, wk = d, key
        report(f'{label}, {tag}: sources and densities', worst < 1e-11,
               f'max rel. diff {worst:.1e} ({wk}; {len(pairs)} arrays)')
        out = None


pieces_check('NH2 6-31G ROHF fc', NH2, '6-31g', 1, frozen=1,
             blocks=((1, 1, 2),))
pieces_check('CH2 cc-pVDZ ROHF', CH2, 'cc-pvdz', 2, blocks=((3, 2, 5),))

# ---------------------------------------------------------------- 2, 3
print('2. Λ against PySCF; 3. gradient against finite differences '
      '(4e-3/2e-3 Bohr)')


def lambda_check(label, mol, mf, mc, frozen):
    r, eris = host_cc(mol, mf, mc, frozen)
    e = r.energy(mc.t1, mc.t2, eris)
    report(f'{label}: PySCF energy of the GPU amplitudes',
           abs(e - mc.e_corr) < 1e-10, f'{abs(e - mc.e_corr):.1e}')
    t = time.perf_counter()
    mc.solve_lambda()
    tl = time.perf_counter() - t
    _, l1h, l2h = uccsd_lambda.kernel(r, eris, mc.t1, mc.t2, max_cycle=300,
                                      tol=1e-11, verbose=0)
    d = max(abs(x - y).max() for x, y in zip(mc.l1 + mc.l2, l1h + l2h))
    report(f'{label}: CCSD l1, l2 vs uccsd_lambda', d < 1e-9,
           f'{d:.1e} (GPU {tl:.1f} s)')
    return r, eris


def fd_check(label, atoms, basis, spin, charge=0, jk=None, frozen=0,
             comps=None, ccsd_t=True, lam=False, z_tol=1e-10):
    mol, mf, frozen = setup(atoms, basis, spin, charge, jk, frozen)
    t = time.perf_counter()
    mc = gpu_cc(mf, frozen)
    tc = time.perf_counter() - t
    r = eris = None
    if lam:
        r, eris = lambda_check(label, mol, mf, mc, frozen)
    gr = mc.Gradients(ccsd_t=ccsd_t)
    gr.z_tol = z_tol
    t = time.perf_counter()
    g = gr.kernel()
    tg = time.perf_counter() - t
    st = dict(dfuccsd_grad.STATS)
    et = mc.e_t if ccsd_t else 0.
    de = abs(mc._grad_ecorr - mc.e_corr - et)
    report(f'{label}: E_c from the densities', de < 1e-10, f'{de:.1e}')
    if lam and ccsd_t:
        conv, l1h, l2h = uccsd_t_lambda.kernel(r, eris, mc.t1, mc.t2,
                                               max_cycle=300, tol=1e-11,
                                               verbose=0)
        d = max(abs(x - y).max() for x, y in zip(mc.l1 + mc.l2,
                                                 l1h + l2h))
        report(f'{label}: CCSD(T) l1, l2 vs uccsd_t_lambda', d < 1e-9,
               f'{d:.1e}')
    nr, rd = st['|X - X^T|/|X| non-redundant'], st['|X - X^T|/|X| redundant']
    report(f'{label}: Lagrangian stationary in every rotation',
           nr < 1e-8 and rd < 1e-8,
           f'non-redundant {nr:.1e}, redundant {rd:.1e}, '
           f'{st["z_iterations"]} z iterations')
    gs = mf.nuc_grad_method().kernel()
    dm0 = mf.make_rdm1()
    if comps is None:
        comps = [(A, x) for A in range(mol.natm) for x in range(3)]
    w = np.zeros(3)
    for A, x in comps:
        fs = []
        for h in (4e-3, 2e-3):
            es = []
            for sg in (1, -1):
                at = [[a, list(c)] for a, c in atoms]
                at[A][1][x] += sg * h * BOHR
                m = gto.M(atom=at, basis=basis, spin=spin, charge=charge,
                          verbose=0)
                mh = host_rohf(m, jk, dm0)
                cx = gpu_cc(mh, frozen)
                ec = cx.e_corr + (cx.ccsd_t() if ccsd_t else 0.)
                es.append(np.array([ec, mh.e_tot + ec, mh.e_tot]))
            fs.append((es[0] - es[1]) / (2 * h))
        fd = (4 * fs[1] - fs[0]) / 3
        w = np.maximum(w, abs(np.array([g[A, x] - gs[A, x], g[A, x],
                                        gs[A, x]]) - fd))
    ok = w[0] < 1e-8 and w[1] < max(1e-8, 1.5 * w[2])
    report(f'{label}: gradient vs FD ({len(comps)} comps)', ok,
           f'corr {w[0]:.1e}, total {w[1]:.1e} (ROHF floor {w[2]:.1e}); '
           f'CCSD {tc:.1f} s, gradient {tg:.1f} s')
    s = abs(g.sum(axis=0)).max()
    report(f'{label}: translational invariance', s < 1e-8, f'{s:.1e}')
    return mc, g


fd_check('NH2 cc-pVDZ, exact ROHF, all electrons, CCSD(T)', NH2, 'cc-pvdz',
         1, lam=True)
fd_check('CH2 cc-pVDZ, DF-ROHF, frozen 1s, CCSD', CH2, 'cc-pvdz', 2,
         jk='cc-pvdz-jkfit', frozen=1, ccsd_t=False, lam=True,
         comps=[(0, 0), (0, 1), (1, 2), (2, 0), (2, 2)])
fd_check('CH2 cc-pVDZ, DF-ROHF, frozen 1s, CCSD(T)', CH2, 'cc-pvdz', 2,
         jk='cc-pvdz-jkfit', frozen=1, lam=True,
         comps=[(0, 0), (0, 1), (1, 2), (2, 0), (2, 2)])
if not QUICK:
    fd_check('[Fe(H2O)6]3+ def2-SVP, DF-ROHF, frozen core, CCSD(T)', FEAQ,
             'def2-svp', 5, charge=3, jk='def2-universal-jkfit', frozen=-1,
             comps=[(0, 0), (1, 2), (3, 1)])

# ------------------------------------------------------------------ 4
print('4. Closed-shell limit against the restricted DF-CCSD(T) gradient')
from electrolites.dfccsd import DFCCSD                    # noqa: E402
mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
mrh = hscf.RHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
mrh.conv_tol, mrh.conv_tol_grad = 1e-12, 1e-10
mrh.kernel()
mr = DFCCSD(mrh.to_gpu(), frozen=1)
mr.conv_tol, mr.conv_tol_normt, mr.max_cycle, mr.verbose = 1e-13, 1e-11, \
    300, 0
mr.kernel()
grr = mr.Gradients(ccsd_t=True)
grr.z_tol = 1e-10
g_r = grr.kernel()
mro = hscf.ROHF(mol).density_fit(auxbasis='cc-pvdz-jkfit')
mro.mo_coeff, mro.mo_occ = mrh.mo_coeff, mrh.mo_occ
mro.mo_energy, mro.e_tot, mro.converged = mrh.mo_energy, mrh.e_tot, True
mu = gpu_cc(mro, 1)
gru = mu.Gradients(ccsd_t=True)
gru.z_tol = 1e-10
g_u = gru.kernel()
d = abs(g_u - g_r).max()
report('water cc-pVDZ DF-SCF fc: ROHF-CCSD(T) vs RCCSD(T) gradient',
       d < 1e-9, f'{d:.1e} (E(T) {mu.e_t - mr.e_t:.1e})')

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails
                                       else ''))
sys.exit(1 if fails else 0)
