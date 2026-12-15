"""PySCF's UCCSD(T) Lagrangian pieces (``cc.uccsd_t_lambda
.make_intermediates`` and the (T) parts of ``cc.uccsd_t_rdm``) in numpy
on explicit integral blocks: the reference of tests/test_dfuccsd_t_grad.py
and tests/test_dfuccsd_rohf_grad.py."""
import numpy as np
from pyscf import lib

E = np.einsum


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
