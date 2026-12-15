"""Density-fitted open-shell CCSD(T) analytic nuclear gradients on the GPU
(``electrolites.dfuccsd_t_grad`` with ``dfuccsd_grad``; roadmap M2
correlation track item 9, plan row E04, UCC(T) part).

PySCF has the UCCSD(T) Λ sources and density increments
(``cc.uccsd_t_lambda``, ``cc.uccsd_t_rdm``; autodiff of the energy gives
the same to 1e-17), but its ``grad.uccsd_t`` disagrees with finite
differences. The checks:

1. **Lagrangian pieces.** Every output of ``dfuccsd_t_grad.lagrangian``
   (E(T) per spin case, the Λ sources, the oo/vv/vo blocks, the dovov-,
   dooov- and o v^3-type increments and their contraction with c) against
   PySCF's formulas evaluated in numpy on the same fitted integrals:
   NH2 (6-31G, frozen 1s) with the default slabs and with blocks of one b
   and one I (the second pass over A blocks), CH2 triplet (cc-pVDZ, all
   electrons) with small blocks. E(T) also against item 7's energy kernel.
2. **Λ against PySCF.** The CCSD(T) λ of the gradient against
   ``uccsd_t_lambda.kernel`` with the same RI basis (NH2, CH2).
3. **Gradient against finite differences** of E_corr + E(T) (Richardson,
   4e-3/2e-3 Bohr; displaced UHFs on the host to max |g| < 1e-12), held to
   1e-8: NH2 (cc-pVDZ, exact UHF, all electrons), CH2 triplet (cc-pVDZ,
   DF-UHF, frozen 1s), FeCl4- (S = 5/2, def2-SVP, DF-UHF, frozen core);
   full mode adds [Fe(H2O)6]3+ (S = 5/2, def2-SVP). E_corr + E(T) rebuilt
   from the response densities, and translational invariance.
4. **Closed-shell limit.** On a closed-shell UHF the DF-UCCSD(T) gradient
   equals the restricted ``DFCCSD`` one (item 6).
5. **Λ kinds.** A CCSD gradient after the CCSD(T) one re-solves the CCSD
   Λ and reproduces the first CCSD gradient.

    python tests/test_dfuccsd_t_grad.py [quick]   # quick: no [Fe(H2O)6]3+
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, df, lib
from pyscf import scf as hscf
from pyscf.cc import dfuccsd as hdfuccsd
from pyscf.cc import uccsd_t_lambda
from pyscf.data.elements import chemcore

from electrolites import dfuccsd_t_grad
from electrolites.dfuccsd import DFUCCSD
from electrolites.eom_gpu import _on_pool

fails = []
QUICK = 'quick' in sys.argv[1:]
MOLS = 'benchmarks/molecules/'
TOL_G = 1e-8
BOHR = 0.52917721092
E = np.einsum


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:58s} {detail}', flush=True)


def distorted(path_or_atoms, amp=0.05, seed=7):
    if isinstance(path_or_atoms, str):
        lines = open(path_or_atoms).read().splitlines()[2:]
        atoms = [[ln.split()[0], [float(x) for x in ln.split()[1:4]]]
                 for ln in lines if ln.strip()]
    else:
        atoms = [[s, list(c)] for s, c in path_or_atoms]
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
FECL4 = distorted(MOLS + 'tmc_fecl4.xyz')
FEAQ = distorted(hexaaqua(), amp=0.03)


# ------------------------------------------- PySCF's formulas, in numpy


def p6(t):
    return (t + t.transpose(1, 2, 0, 4, 5, 3) + t.transpose(2, 0, 1, 5, 3, 4)
            + t.transpose(0, 2, 1, 3, 5, 4) + t.transpose(2, 1, 0, 5, 4, 3)
            + t.transpose(1, 0, 2, 4, 3, 5))


def r6(w):
    return (w + w.transpose(2, 0, 1, 3, 4, 5) + w.transpose(1, 2, 0, 3, 4, 5)
            - w.transpose(2, 1, 0, 3, 4, 5) - w.transpose(0, 2, 1, 3, 4, 5)
            - w.transpose(1, 0, 2, 3, 4, 5))


def r4(w):
    w = w - w.transpose(0, 2, 1, 3, 4, 5)
    return w + w.transpose(0, 2, 1, 3, 5, 4)


def ref(t1, t2, B, focka, fockb):
    """B: dict of blocks by PySCF eris names (ovvv, ovVV, OVvv, OVVV, ovoo,
    ovOO, OVoo, OVOO, ovov, ovOV, OVOV)."""
    t1a, t1b = t1
    t2aa, t2ab, t2bb = t2
    oa, ob, va, vb = t2ab.shape
    ea, eb = focka.diagonal(), fockb.diagonal()
    eia = ea[:oa, None] - ea[oa:]
    eIA = eb[:ob, None] - eb[ob:]
    fvo = focka[oa:, :oa]
    fVO = fockb[ob:, :ob]
    o = {}
    l1a = np.zeros_like(t1a)
    l1b = np.zeros_like(t1b)
    l2aa = np.zeros_like(t2aa)
    l2ab = np.zeros_like(t2ab)
    l2bb = np.zeros_like(t2bb)
    goo = np.zeros((oa, oa))
    gOO = np.zeros((ob, ob))
    gvv = np.zeros((va, va))
    gVV = np.zeros((vb, vb))
    gvo = np.zeros((va, oa))
    gVO = np.zeros((vb, ob))
    dovov = np.zeros((oa, va, oa, va))
    dOVOV = np.zeros((ob, vb, ob, vb))
    dovOV = np.zeros((oa, va, ob, vb))
    dooov = np.zeros((oa, oa, oa, va))
    dOOOV = np.zeros((ob, ob, ob, vb))
    dooOV = np.zeros((oa, oa, ob, vb))
    dOOov = np.zeros((ob, ob, oa, va))
    dovvv = np.zeros((oa, va, va, va))
    dOVVV = np.zeros((ob, vb, vb, vb))
    dovVV = np.zeros((oa, va, vb, vb))
    dOVvv = np.zeros((ob, vb, va, va))
    et = {}
    for s in (0, 1):
        if s == 0:
            t1s, t2s, ovvv, ovoo, ovov, fv, ei = (t1a, t2aa, B['ovvv'],
                                                 B['ovoo'], B['ovov'], fvo,
                                                 eia)
        else:
            t1s, t2s, ovvv, ovoo, ovov, fv, ei = (t1b, t2bb, B['OVVV'],
                                                 B['OVOO'], B['OVOV'], fVO,
                                                 eIA)
        d3 = lib.direct_sum('ia+jb+kc->ijkabc', ei, ei, ei)
        w = E('ijae,kceb->ijkabc', t2s, ovvv)
        w -= E('mkbc,iajm->ijkabc', t2s, ovoo)
        v = E('jbkc,ia->ijkabc', ovov, t1s)
        v += E('jkbc,ai->ijkabc', t2s, fv) * .5
        et['aaa' if s == 0 else 'bbb'] = .25 * E(
            'ijkabc,ijkabc', p6(w + v) / d3, r6(w))
        rw = r6(p6(w)) / d3
        l1 = E('ijkabc,jbkc->ia', rw, ovov) * .25
        wvd = r6(p6(w * 2 + v)) / d3
        l2 = E('ijkabc,kceb->ijae', wvd, ovvv)
        l2 -= E('ijkabc,iajm->mkbc', wvd, ovoo)
        l2 = l2 + l2.transpose(1, 0, 3, 2)
        l2 += E('ijkabc,ai->jkbc', rw, fv)
        l2 *= .5
        wvd1 = p6(w + v) / d3
        g_oo = E('iklabc,jklabc->ij', wvd1, rw) * .125
        g_vv = E('ijkacd,ijkbcd->ab', wvd1, rw) * .125
        g_vo = E('jkbc,ijkabc->ai', t2s, rw) * .125
        d_ovov = E('ia,ijkabc->jbkc', t1s, rw) * .25
        d_ooov = -E('mkbc,ijkabc->jmia', t2s, wvd) * .125
        d_ovvv = E('kjcf,ijkabc->iafb', t2s, wvd) * .125
        if s == 0:
            l1a += l1
            l2aa += l2
            goo += g_oo
            gvv += g_vv
            gvo += g_vo
            dovov += d_ovov
            dooov += d_ooov
            dovvv += d_ovvv
        else:
            l1b += l1
            l2bb += l2
            gOO += g_oo
            gVV += g_vv
            gVO += g_vo
            dOVOV += d_ovov
            dOOOV += d_ooov
            dOVVV += d_ovvv
    # baa
    d3 = lib.direct_sum('ia+jb+kc->ijkabc', eIA, eia, eia)
    w = E('jIeA,kceb->IjkAbc', t2ab, B['ovvv']) * 2
    w += E('jIbE,kcEA->IjkAbc', t2ab, B['ovVV']) * 2
    w += E('jkbe,IAec->IjkAbc', t2aa, B['OVvv'])
    w -= E('mIbA,kcjm->IjkAbc', t2ab, B['ovoo']) * 2
    w -= E('jMbA,kcIM->IjkAbc', t2ab, B['ovOO']) * 2
    w -= E('jmbc,IAkm->IjkAbc', t2aa, B['OVoo'])
    v = E('jbkc,IA->IjkAbc', B['ovov'], t1b)
    v += E('kcIA,jb->IjkAbc', B['ovOV'], t1a) * 2
    v += E('jkbc,AI->IjkAbc', t2aa, fVO) * .5
    v += E('kIcA,bj->IjkAbc', t2ab, fvo) * 2
    rw = r4(w) / d3
    et['baa'] = .25 * E('ijkabc,ijkabc', w + v, rw)
    l1a += E('ijkabc,kcia->jb', rw, B['ovOV']) * .5
    l1b += E('ijkabc,jbkc->ia', rw, B['ovov']) * .25
    wvd = r4(w * 2 + v) / d3
    l2 = E('ijkabc,iaec->jkbe', wvd, B['OVvv'])
    l2 -= E('ijkabc,iakm->jmbc', wvd, B['OVoo'])
    l2 = l2 + l2.transpose(1, 0, 3, 2)
    l2 += E('ijkabc,ai->jkbc', rw, fVO)
    l2aa += l2 * .5
    l2 = E('ijkabc,kceb->jiea', wvd, B['ovvv'])
    l2 += E('ijkabc,kcea->jibe', wvd, B['ovVV'])
    l2 -= E('ijkabc,kcjm->miba', wvd, B['ovoo'])
    l2 -= E('ijkabc,kcim->jmba', wvd, B['ovOO'])
    l2 += E('ijkabc,bj->kica', rw, fvo)
    l2ab += l2 * .5
    wvd1 = (w + v) / d3
    goo += E('kilabc,kjlabc->ij', wvd1, rw) * .25
    goo += E('kliabc,kljabc->ij', wvd1, rw) * .25
    gOO += E('iklabc,jklabc->ij', wvd1, rw) * .25
    gvv += E('ijkcad,ijkcbd->ab', wvd1, rw) * .25
    gvv += E('ijkcda,ijkcdb->ab', wvd1, rw) * .25
    gVV += E('ijkacd,ijkbcd->ab', wvd1, rw) * .25
    gvo += E('kica,ijkabc->bj', t2ab, rw) * .5
    gVO += E('jkbc,ijkabc->ai', t2aa, rw) * .125
    dovvv += E('jiea,ijkabc->kceb', t2ab, wvd) * .25
    dovVV += E('jibe,ijkabc->kcea', t2ab, wvd) * .25
    dOVvv += E('jkbe,ijkabc->iaec', t2aa, wvd) * .125
    dooov -= E('miba,ijkabc->jmkc', t2ab, wvd) * .25
    dOOov -= E('jmba,ijkabc->imkc', t2ab, wvd) * .25
    dooOV -= E('jmbc,ijkabc->kmia', t2aa, wvd) * .125
    dovov += E('ia,ijkabc->jbkc', t1b, rw) * .25
    dovOV += E('jb,ijkabc->kcia', t1a, rw) * .25
    # bba
    d3 = lib.direct_sum('ia+jb+kc->ijkabc', eia, eIA, eIA)
    w = E('ijae,kceb->ijkabc', t2ab, B['OVVV']) * 2
    w += E('ijeb,kcea->ijkabc', t2ab, B['OVvv']) * 2
    w += E('jkbe,iaec->ijkabc', t2bb, B['ovVV'])
    w -= E('imab,kcjm->ijkabc', t2ab, B['OVOO']) * 2
    w -= E('mjab,kcim->ijkabc', t2ab, B['OVoo']) * 2
    w -= E('jmbc,iakm->ijkabc', t2bb, B['ovOO'])
    v = E('jbkc,ia->ijkabc', B['OVOV'], t1a)
    v += E('iakc,jb->ijkabc', B['ovOV'], t1b) * 2
    v += E('JKBC,ai->iJKaBC', t2bb, fvo) * .5
    v += E('iKaC,BJ->iJKaBC', t2ab, fVO) * 2
    rw = r4(w) / d3
    et['abb'] = .25 * E('ijkabc,ijkabc', w + v, rw)
    l1a += E('ijkabc,jbkc->ia', rw, B['OVOV']) * .25
    l1b += E('ijkabc,iakc->jb', rw, B['ovOV']) * .5
    wvd = r4(w * 2 + v) / d3
    l2 = E('ijkabc,iaec->jkbe', wvd, B['ovVV'])
    l2 -= E('ijkabc,iakm->jmbc', wvd, B['ovOO'])
    l2 = l2 + l2.transpose(1, 0, 3, 2)
    l2 += E('ijkabc,ai->jkbc', rw, fvo)
    l2bb += l2 * .5
    l2 = E('ijkabc,kceb->ijae', wvd, B['OVVV'])
    l2 += E('ijkabc,kcea->ijeb', wvd, B['OVvv'])
    l2 -= E('ijkabc,kcjm->imab', wvd, B['OVOO'])
    l2 -= E('ijkabc,kcim->mjab', wvd, B['OVoo'])
    l2 += E('ijkabc,bj->ikac', rw, fVO)
    l2ab += l2 * .5
    wvd1 = (w + v) / d3
    goo += E('iklabc,jklabc->ij', wvd1, rw) * .25
    gOO += E('kilabc,kjlabc->ij', wvd1, rw) * .25
    gOO += E('kliabc,kljabc->ij', wvd1, rw) * .25
    gvv += E('ijkacd,ijkbcd->ab', wvd1, rw) * .25
    gVV += E('ijkcad,ijkcbd->ab', wvd1, rw) * .25
    gVV += E('ijkcda,ijkcdb->ab', wvd1, rw) * .25
    gVO += E('ikac,ijkabc->bj', t2ab, rw) * .5
    gvo += E('jkbc,ijkabc->ai', t2bb, rw) * .125
    dOVVV += E('ijae,ijkabc->kceb', t2ab, wvd) * .25
    dOVvv += E('ijeb,ijkabc->kcea', t2ab, wvd) * .25
    dovVV += E('jkbe,ijkabc->iaec', t2bb, wvd) * .125
    dOOOV -= E('imab,ijkabc->jmkc', t2ab, wvd) * .25
    dooOV -= E('mjab,ijkabc->imkc', t2ab, wvd) * .25
    dOOov -= E('jmbc,ijkabc->kmia', t2bb, wvd) * .125
    dOVOV += E('ia,ijkabc->jbkc', t1a, rw) * .25
    dovOV += E('jb,ijkabc->iakc', t1b, rw) * .25
    o.update(e_parts=et, l1=(l1a, l1b), l2=(l2aa, l2ab, l2bb),
             goo=(goo, gOO), gvv=(gvv, gVV), gvo=(gvo, gVO),
             dovov=(dovov, dOVOV), dovOV=dovOV, dooov=(dooov, dOOOV),
             dooOV=dooOV, dOOov=dOOov, dovvv=(dovvv, dOVVV), dovVV=dovVV,
             dOVvv=dOVvv)
    return o


def host_uhf(mol, jk=None, dm0=None):
    """PySCF UHF to an orbital-gradient norm of 1e-12 (Newton where DIIS
    stalls)."""
    def gmax(m):
        return abs(m.get_grad(m.mo_coeff, m.mo_occ)).max()
    mf = hscf.UHF(mol)
    if jk:
        mf = mf.density_fit(auxbasis=jk)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-12, 400
    mf.kernel(dm0=dm0)
    if gmax(mf) > 1e-12:
        mf = mf.newton()
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-12
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    g = gmax(mf)
    assert g < 1e-11, f'host UHF not converged (max |g| {g:.1e})'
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
    mf = host_uhf(mol, jk)
    return mol, mf, frozen


# ------------------------------------------------------------------ 1
print('1. Lagrangian pieces against PySCF\'s formulas on the same '
      'integrals')


def pieces_check(label, atoms, basis, spin, frozen=0, blocks=()):
    mol, mf, frozen = setup(atoms, basis, spin, frozen=frozen)
    mc = gpu_cc(mf, frozen)
    et7 = mc.ccsd_t()
    eris = mc.ao2mo()
    ints = eris.ints
    Ca = mc._active()
    no = ints.nocc
    cf = [ints.ri.fit(ints.ri.raw(Ca[s], Ca[s]))[1] for s in (0, 1)]
    c = [(cf[s][:no[s], no[s]:], cf[s][no[s]:, no[s]:]) for s in (0, 1)]
    B = {}
    for nm in ('ovvv', 'ovVV', 'OVvv', 'OVVV'):
        s1, s2 = int(nm[0].isupper()), int(nm[2].isupper())
        B[nm] = cp.asnumpy(ints.ovvv(s1, s2, 0, no[s1]))
    for nm in ('ovoo', 'ovOO', 'OVoo', 'OVOO', 'ovov', 'ovOV', 'OVOV'):
        B[nm] = cp.asnumpy(ints.block(nm))
    r = ref(tuple(np.asarray(x) for x in mc.t1),
            tuple(np.asarray(x) for x in mc.t2), B,
            cp.asnumpy(eris.focka), cp.asnumpy(eris.fockb))
    cn = [(cp.asnumpy(x), cp.asnumpy(y)) for x, y in c]
    h = [E('iafb,fbP->iaP', r['dovvv'][s], cn[s][1]) for s in (0, 1)]
    u = [E('iafb,iaP->fbP', r['dovvv'][s], cn[s][0]) for s in (0, 1)]
    h[0] += E('iaFB,FBP->iaP', r['dovVV'], cn[1][1])
    u[1] += E('iaFB,iaP->FBP', r['dovVV'], cn[0][0])
    h[1] += E('IAfb,fbP->IAP', r['dOVvv'], cn[0][1])
    u[0] += E('IAfb,IAP->fbP', r['dOVvv'], cn[1][0])
    for nb, ni, na in ((None, None, None),) + tuple(blocks):
        t = time.perf_counter()
        out = _on_pool(dfuccsd_t_grad.lagrangian)(
            eris, mc.t1, mc.t2, c=c, keep=True, nb=nb, ni=ni, na=na)
        tg = time.perf_counter() - t
        tag = 'default slabs' if nb is None else f'blocks {nb}/{ni}/{na}'
        de = max(abs(out['e_parts'][k] - r['e_parts'][k])
                 for k in r['e_parts'])
        report(f'{label}, {tag}: E(T) per spin case', de < 1e-14,
               f'{de:.1e} (vs energy kernel {out["e_t"] - et7:.1e}; '
               f'{tg:.1f} s)')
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


pieces_check('NH2 6-31G fc', NH2, '6-31g', 1, frozen=1,
             blocks=((1, 1, 2),))
pieces_check('CH2 cc-pVDZ', CH2, 'cc-pvdz', 2, blocks=((3, 2, 5),))

# ---------------------------------------------------------------- 2, 3
print('2. Λ against PySCF uccsd_t_lambda; 3. gradient against finite '
      'differences (4e-3/2e-3 Bohr)')


def fd_check(label, atoms, basis, spin, charge=0, jk=None, frozen=0,
             comps=None, lam=False):
    mol, mf, frozen = setup(atoms, basis, spin, charge, jk, frozen)
    t = time.perf_counter()
    mc = gpu_cc(mf, frozen)
    tc = time.perf_counter() - t
    gr = mc.Gradients(ccsd_t=True)
    gr.z_tol = 1e-10
    t = time.perf_counter()
    g = gr.kernel()
    tg = time.perf_counter() - t
    de = abs(mc._grad_ecorr - mc.e_corr - mc.e_t)
    report(f'{label}: E_corr + E(T) from the densities', de < 1e-10,
           f'{de:.1e}')
    if lam:
        r = hdfuccsd.UCCSD(mf, frozen=frozen or None, mo_coeff=mc.mo_coeff,
                           mo_occ=mc.mo_occ)
        r.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
        r.verbose = 0
        eris = r.ao2mo()
        conv, l1h, l2h = uccsd_t_lambda.kernel(r, eris, mc.t1, mc.t2,
                                               max_cycle=300, tol=1e-11,
                                               verbose=0)
        d = max(abs(x - y).max() for x, y in zip(mc.l1 + mc.l2, l1h + l2h))
        report(f'{label}: CCSD(T) l1, l2 vs PySCF',
               d < 1e-9 and conv and mc.converged_lambda, f'{d:.1e}')
    gs = mf.to_gpu().nuc_grad_method().kernel()
    dm0 = mf.make_rdm1()
    if comps is None:
        comps = [(A, x) for A in range(mol.natm) for x in range(3)]
    errc = 0.
    for A, x in comps:
        fs = []
        for h in (4e-3, 2e-3):
            es = []
            for s in (1, -1):
                at = [[a, list(r)] for a, r in atoms]
                at[A][1][x] += s * h * BOHR
                m = gto.M(atom=at, basis=basis, spin=spin, charge=charge,
                          verbose=0)
                cx = gpu_cc(host_uhf(m, jk, dm0), frozen)
                es.append(cx.e_corr + cx.ccsd_t())
            fs.append((es[0] - es[1]) / (2 * h))
        fd = (4 * fs[1] - fs[0]) / 3
        errc = max(errc, abs((g[A, x] - gs[A, x]) - fd))
    st = dfuccsd_t_grad.STATS
    report(f'{label}: correlation gradient vs FD ({len(comps)} comps)',
           errc < TOL_G, f'{errc:.1e} (CCSD {tc:.1f} s, (T) gradient '
           f'{tg:.1f} s of which triples {st.get("triples_s", 0):.1f} s)')
    s = abs(g.sum(axis=0)).max()
    report(f'{label}: translational invariance', s < 1e-8, f'{s:.1e}')
    return mc, g


fd_check('NH2 cc-pVDZ, exact UHF, all electrons', NH2, 'cc-pvdz', 1,
         lam=True)
fd_check('CH2 cc-pVDZ, DF-UHF, frozen 1s', CH2, 'cc-pvdz', 2,
         jk='cc-pvdz-jkfit', frozen=1, lam=True,
         comps=[(0, 0), (0, 1), (1, 2), (2, 0), (2, 2)])
fd_check('FeCl4- def2-SVP, DF-UHF, frozen core', FECL4, 'def2-svp', 5,
         charge=-1, jk='def2-universal-jkfit', frozen=-1,
         comps=[(0, 0), (1, 1), (3, 2)])
if not QUICK:
    fd_check('[Fe(H2O)6]3+ def2-SVP, DF-UHF, frozen core', FEAQ, 'def2-svp',
             5, charge=3, jk='def2-universal-jkfit', frozen=-1,
             comps=[(0, 0), (1, 2), (3, 1)])

# ------------------------------------------------------------------ 4
print('4. Closed-shell limit against the restricted DFCCSD(T) gradient')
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
mu = DFUCCSD(hscf.addons.convert_to_uhf(mrh).to_gpu(), frozen=1)
mu.conv_tol, mu.conv_tol_normt, mu.max_cycle, mu.verbose = 1e-13, 1e-11, \
    300, 0
mu.kernel()
gru = mu.Gradients(ccsd_t=True)
gru.z_tol = 1e-10
g_u = gru.kernel()
d = abs(g_u - g_r).max()
report('water cc-pVDZ DF-SCF fc: UCCSD(T) vs RCCSD(T) gradient', d < 1e-9,
       f'{d:.1e} (E(T) {mu.e_t - mr.e_t:.1e})')

# ------------------------------------------------------------------ 5
print('5. Λ kinds: CCSD, CCSD(T), CCSD again')
mol, mf, frozen = setup(NH2, 'cc-pvdz', 1, frozen=1)
mc = gpu_cc(mf, frozen)
g0 = mc.Gradients().kernel()
g1 = mc.Gradients(ccsd_t=True).kernel()
g2 = mc.Gradients().kernel()
d = abs(g2 - g0).max()
report('NH2 cc-pVDZ fc: CCSD gradient after the CCSD(T) one', d < 1e-10,
       f'{d:.1e} ((T) changes it by {abs(g1 - g0).max():.1e})')

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails
                                       else ''))
sys.exit(1 if fails else 0)
