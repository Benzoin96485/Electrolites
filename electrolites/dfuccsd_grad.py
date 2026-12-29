"""DF-UCCSD Λ equations, response densities and analytic nuclear gradients
on the GPU (roadmap M2, correlation track item 8; `docs/M2_DFUCCSD_GRAD.md`).

The energy is item 7's DF-UCCSD (``electrolites.dfuccsd``) on a UHF
reference. Its gradient is item 5's (``dfccsd.grad_elec``), spin-resolved:

- **Λ.** PySCF's ``uccsd_lambda`` (``make_intermediates``,
  ``update_lambda``) on the device arrays of the ``DFUCCSD`` eris. The
  o v^3 blocks come from B in occupied slices and the l2 ladder from
  ``_UInts.ladder``. PySCF's four v^3 o intermediates W_vvvo are kept
  when they fit in 30% of the free memory; otherwise each iteration
  contracts their pieces with l2 directly (o^2 v^2 intermediates and the
  o v^3 slices), so the resident memory stays O(o^2 v^2).
- **Densities.** PySCF's ``uccsd_rdm._gamma1_intermediates`` and
  ``_gamma2_outcore``. The 2-RDM blocks are not placed into a 2-RDM: each
  is contracted at once with the fitted coefficients c^P_rs of its
  right-hand spin, into g^P_s,pq = sum_{s' rs} Gamma^{s s'}_pqrs
  c^P_{s' rs}. The v^4 blocks are built in slices of their first
  virtual, the o v^3 blocks in slices of their occupied index.
- **Orbital response.** Per spin, as ``dfccsd.grad_elec`` with the UHF
  Fock response (``dfmp2_grad._uhf_response``): J of the total density,
  K of the spin's own.
- **ROHF references** (item 10, `docs/M2_ROCCSD_GRAD.md`): the same Λ and
  densities on item 7's semicanonical ROHF orbitals (their f_ov terms
  included), with item 3's exact ROHF Z-vector and a frozen core fixed by
  the Roothaan Fock matrix (``_grad_rohf``).

    mycc = DFUCCSD(mf, frozen=ncore).run()     # mf: GPU4PySCF UHF or ROHF
    g = mycc.Gradients().kernel()
"""
import time

import numpy as np
import cupy as cp

from pyscf import lib
from pyscf.lib import logger

from electrolites import dfmp2_grad
from electrolites.dfuccsd import (_ein, _oblk, _Pack, make_tau, _avail)

STATS = {}


def _stage(name, t):
    cp.cuda.Stream.null.synchronize()
    now = time.perf_counter()
    STATS[name] = STATS.get(name, 0.) + now - t
    return now


# ------------------------------------------------------------------ Λ
class _Imds:
    pass


def _w_direct(mycc, nocca, noccb, nvira, nvirb):
    """True: contract W_vvvo's pieces with l2 every iteration rather than
    store W_vvvo. W is stored if it takes at most 30% of the free memory
    and does not push solve_lambda's DIIS vectors off the device (they
    cost about 1.7 s per Λ iteration on the host at [Fe(H2O)6]3+/
    def2-TZVP, more than the direct terms)."""
    nw = 8 * (nvira ** 3 * nocca + nvirb ** 3 * noccb
              + nvirb ** 2 * nvira * nocca + nvira ** 2 * nvirb * noccb)
    nvec = (nocca * nvira + noccb * nvirb + nocca * noccb * nvira * nvirb
            + nocca * (nocca - 1) * nvira * (nvira - 1) // 4
            + noccb * (noccb - 1) * nvirb * (nvirb - 1) // 4)
    ndiis = 2 * getattr(mycc, 'diis_space', 6) * 8 * nvec
    avail = _avail()
    if nw > .3 * avail:
        return True
    return ndiis < .2 * avail and ndiis >= .2 * (avail - nw)


def make_intermediates(mycc, t1, t2, eris):
    """PySCF ``uccsd_lambda.make_intermediates`` on the device. The v^3 o
    intermediates W_vvvo are formed only if they fit (``_lambda_direct``
    forces the choice); otherwise ``update_lambda`` contracts their
    pieces with l2 directly from copies of the v4 blocks."""
    ints = eris.ints
    t1a, t1b = t1
    t2aa, t2ab, t2bb = t2
    nocca, nvira = t1a.shape
    noccb, nvirb = t1b.shape
    fooa = eris.focka[:nocca, :nocca]
    fova = eris.focka[:nocca, nocca:]
    fvoa = eris.focka[nocca:, :nocca]
    fvva = eris.focka[nocca:, nocca:]
    foob = eris.fockb[:noccb, :noccb]
    fovb = eris.fockb[:noccb, noccb:]
    fvob = eris.fockb[noccb:, :noccb]
    fvvb = eris.fockb[noccb:, noccb:]

    tauaa, tauab, taubb = make_tau(t2, t1, t1)

    ovov = eris.ovov
    ovov = ovov - ovov.transpose(0, 3, 2, 1)
    OVOV = eris.OVOV
    OVOV = OVOV - OVOV.transpose(0, 3, 2, 1)
    ovOV = eris.ovOV

    v1a = fvva - _ein('ja,jb->ba', fova, t1a)
    v1b = fvvb - _ein('ja,jb->ba', fovb, t1b)
    v1a += _ein('jcka,jkbc->ba', ovov, tauaa) * .5
    v1a -= _ein('jaKC,jKbC->ba', ovOV, tauab) * .5
    v1a -= _ein('kaJC,kJbC->ba', ovOV, tauab) * .5
    v1b += _ein('jcka,jkbc->ba', OVOV, taubb) * .5
    v1b -= _ein('kcJA,kJcB->BA', ovOV, tauab) * .5
    v1b -= _ein('jcKA,jKcB->BA', ovOV, tauab) * .5

    v2a = fooa + _ein('ib,jb->ij', fova, t1a)
    v2b = foob + _ein('ib,jb->ij', fovb, t1b)
    v2a += _ein('ibkc,jkbc->ij', ovov, tauaa) * .5
    v2a += _ein('ibKC,jKbC->ij', ovOV, tauab)
    v2b += _ein('ibkc,jkbc->ij', OVOV, taubb) * .5
    v2b += _ein('kcIB,kJcB->IJ', ovOV, tauab)

    ovoo = eris.ovoo
    ovoo = ovoo - ovoo.transpose(2, 1, 0, 3)
    OVOO = eris.OVOO
    OVOO = OVOO - OVOO.transpose(2, 1, 0, 3)
    OVoo = eris.OVoo
    ovOO = eris.ovOO
    v2a -= _ein('ibkj,kb->ij', ovoo, t1a)
    v2a += _ein('KBij,KB->ij', OVoo, t1b)
    v2b -= _ein('ibkj,kb->ij', OVOO, t1b)
    v2b += _ein('kbIJ,kb->IJ', ovOO, t1a)

    v5a = fvoa + _ein('kc,jkbc->bj', fova, t2aa)
    v5a += _ein('KC,jKbC->bj', fovb, t2ab)
    v5b = fvob + _ein('kc,jkbc->bj', fovb, t2bb)
    v5b += _ein('kc,kJcB->BJ', fova, t2ab)
    tmp = fova - _ein('kdlc,ld->kc', ovov, t1a)
    tmp += _ein('kcLD,LD->kc', ovOV, t1b)
    v5a += _ein('kc,kb,jc->bj', tmp, t1a, t1a)
    tmp = fovb - _ein('kdlc,ld->kc', OVOV, t1b)
    tmp += _ein('ldKC,ld->KC', ovOV, t1a)
    v5b += _ein('kc,kb,jc->bj', tmp, t1b, t1b)
    v5a -= _ein('lckj,klbc->bj', ovoo, t2aa) * .5
    v5a -= _ein('LCkj,kLbC->bj', OVoo, t2ab)
    v5b -= _ein('LCKJ,KLBC->BJ', OVOO, t2bb) * .5
    v5b -= _ein('lcKJ,lKcB->BJ', ovOO, t2ab)

    oooo = eris.oooo
    OOOO = eris.OOOO
    ooOO = eris.ooOO
    woooo = _ein('icjl,kc->ikjl', ovoo, t1a)
    wOOOO = _ein('icjl,kc->ikjl', OVOO, t1b)
    wooOO = _ein('icJL,kc->ikJL', ovOO, t1a)
    wooOO += _ein('JCil,KC->ilJK', OVoo, t1b)
    woooo += (oooo - oooo.transpose(0, 3, 2, 1)) * .5
    wOOOO += (OOOO - OOOO.transpose(0, 3, 2, 1)) * .5
    wooOO += ooOO
    woooo += _ein('icjd,klcd->ikjl', ovov, tauaa) * .25
    wOOOO += _ein('icjd,klcd->ikjl', OVOV, taubb) * .25
    wooOO += _ein('icJD,kLcD->ikJL', ovOV, tauab)

    v4ovvo = _ein('jbld,klcd->jbck', ovov, t2aa)
    v4ovvo += _ein('jbLD,kLcD->jbck', ovOV, t2ab)
    v4ovvo += eris.ovvo
    v4ovvo -= eris.oovv.transpose(0, 3, 2, 1)
    v4OVVO = _ein('jbld,klcd->jbck', OVOV, t2bb)
    v4OVVO += _ein('ldJB,lKdC->JBCK', ovOV, t2ab)
    v4OVVO += eris.OVVO
    v4OVVO -= eris.OOVV.transpose(0, 3, 2, 1)
    v4OVvo = _ein('ldJB,klcd->JBck', ovOV, t2aa)
    v4OVvo += _ein('JBLD,kLcD->JBck', OVOV, t2ab)
    v4OVvo += eris.OVvo
    v4ovVO = _ein('jbLD,KLCD->jbCK', ovOV, t2bb)
    v4ovVO += _ein('jbld,lKdC->jbCK', ovov, t2ab)
    v4ovVO += eris.ovVO
    v4oVVo = _ein('jdLB,kLdC->jBCk', ovOV, t2ab)
    v4oVVo -= eris.ooVV.transpose(0, 3, 2, 1)
    v4OvvO = _ein('lbJD,lKcD->JbcK', ovOV, t2ab)
    v4OvvO -= eris.OOvv.transpose(0, 3, 2, 1)

    woovo = _ein('ibck,jb->ijck', v4ovvo, t1a)
    wOOVO = _ein('ibck,jb->ijck', v4OVVO, t1b)
    wOOvo = _ein('IBck,JB->IJck', v4OVvo, t1b)
    wOOvo -= _ein('IbcK,jb->IKcj', v4OvvO, t1a)
    wooVO = _ein('ibCK,jb->ijCK', v4ovVO, t1a)
    wooVO -= _ein('iBCk,JB->ikCJ', v4oVVo, t1b)
    woovo += ovoo.transpose(3, 2, 1, 0) * .5
    wOOVO += OVOO.transpose(3, 2, 1, 0) * .5
    wooVO += OVoo.transpose(3, 2, 1, 0)
    wOOvo += ovOO.transpose(3, 2, 1, 0)
    woovo -= _ein('iclk,jlbc->ikbj', ovoo, t2aa)
    woovo += _ein('LCik,jLbC->ikbj', OVoo, t2ab)
    wOOVO -= _ein('iclk,jlbc->ikbj', OVOO, t2bb)
    wOOVO += _ein('lcIK,lJcB->IKBJ', ovOO, t2ab)
    wooVO -= _ein('iclk,lJcB->ikBJ', ovoo, t2ab)
    wooVO += _ein('LCik,JLBC->ikBJ', OVoo, t2bb)
    wooVO -= _ein('icLK,jLcB->ijBK', ovOO, t2ab)
    wOOvo -= _ein('ICLK,jLbC->IKbj', OVOO, t2ab)
    wOOvo += _ein('lcIK,jlbc->IKbj', ovOO, t2aa)
    wOOvo -= _ein('IClk,lJbC->IJbk', OVoo, t2ab)

    # PySCF's v^3 o intermediates W_vvvo (four spin cases), when they fit;
    # otherwise update_lambda contracts their pieces with l2 directly,
    # which needs the v4 blocks as they are here
    direct = getattr(mycc, '_lambda_direct', None)
    if direct is None:
        direct = _w_direct(mycc, nocca, noccb, nvira, nvirb)
    STATS['lambda_direct_w'] = bool(direct)
    v4 = wvvvo = wVVVO = wVVvo = wvvVO = None
    if direct:
        v4 = dict(ovvo=v4ovvo.copy(), OVVO=v4OVVO.copy(),
                  OVvo=v4OVvo.copy(), ovVO=v4ovVO.copy(),
                  oVVo=v4oVVo.copy(), OvvO=v4OvvO.copy())
    else:
        wvvvo = _ein('jack,jb->back', v4ovvo, t1a)
        wVVVO = _ein('jack,jb->back', v4OVVO, t1b)
        wVVvo = _ein('JAck,JB->BAck', v4OVvo, t1b)
        wVVvo -= _ein('jACk,jb->CAbk', v4oVVo, t1a)
        wvvVO = _ein('jaCK,jb->baCK', v4ovVO, t1a)
        wvvVO -= _ein('JacK,JB->caBK', v4OvvO, t1b)
        wvvvo += _ein('lajk,jlbc->back', .25 * ovoo, tauaa)
        wVVVO += _ein('lajk,jlbc->back', .25 * OVOO, taubb)
        wVVvo -= _ein('LAjk,jLcB->BAck', OVoo, tauab)
        wvvVO -= _ein('laJK,lJbC->baCK', ovOO, tauab)

    w3a = _ein('jbck,jb->ck', v4ovvo, t1a)
    w3a += _ein('JBck,JB->ck', v4OVvo, t1b)
    w3b = _ein('jbck,jb->ck', v4OVVO, t1b)
    w3b += _ein('jbCK,jb->CK', v4ovVO, t1a)

    wovvo = v4ovvo
    wOVVO = v4OVVO
    wovVO = v4ovVO
    wOVvo = v4OVvo
    woVVo = v4oVVo
    wOvvO = v4OvvO
    wovvo += _ein('jbld,kd,lc->jbck', ovov, t1a, -t1a)
    wOVVO += _ein('jbld,kd,lc->jbck', OVOV, t1b, -t1b)
    wovVO += _ein('jbLD,KD,LC->jbCK', ovOV, t1b, -t1b)
    wOVvo += _ein('ldJB,kd,lc->JBck', ovOV, t1a, -t1a)
    woVVo += _ein('jdLB,kd,LC->jBCk', ovOV, t1a, t1b)
    wOvvO += _ein('lbJD,KD,lc->JbcK', ovOV, t1b, t1a)
    wovvo -= _ein('jblk,lc->jbck', ovoo, t1a)
    wOVVO -= _ein('jblk,lc->jbck', OVOO, t1b)
    wovVO -= _ein('jbLK,LC->jbCK', ovOO, t1b)
    wOVvo -= _ein('JBlk,lc->JBck', OVoo, t1a)
    woVVo += _ein('LBjk,LC->jBCk', OVoo, t1b)
    wOvvO += _ein('lbJK,lc->JbcK', ovOO, t1a)

    # the o v^3 blocks, in slices of their occupied index
    if nvira > 0 and nocca > 0:
        for p0, p1 in lib.prange(0, nocca, _oblk(nocca, nvira, nvira)):
            ovvv = ints.ovvv(0, 0, p0, p1)
            ovvv = ovvv - ovvv.transpose(0, 3, 2, 1)
            sl = slice(p0, p1)
            v1a -= _ein('jabc,jc->ba', ovvv, t1a[sl])
            v5a += _ein('kdbc,jkcd->bj', ovvv, t2aa[:, sl]) * .5
            woovo[sl] += _ein('idcb,kjbd->ijck', ovvv, tauaa) * .25
            wovvo[sl] += _ein('jbcd,kd->jbck', ovvv, t1a)
            if not direct:
                wvvvo[..., sl] -= ovvv.transpose(3, 2, 1, 0) * .5
                wvvvo += _ein('jacd,kjbd->cabk', ovvv, t2aa[:, sl])
                wvvVO += _ein('jacd,jKdB->caBK', ovvv, t2ab[sl])
            ovvv = None
    if nvirb > 0 and noccb > 0:
        for p0, p1 in lib.prange(0, noccb, _oblk(noccb, nvirb, nvirb)):
            OVVV = ints.ovvv(1, 1, p0, p1)
            OVVV = OVVV - OVVV.transpose(0, 3, 2, 1)
            sl = slice(p0, p1)
            v1b -= _ein('jabc,jc->ba', OVVV, t1b[sl])
            v5b += _ein('KDBC,JKCD->BJ', OVVV, t2bb[:, sl]) * .5
            wOOVO[sl] += _ein('idcb,kjbd->ijck', OVVV, taubb) * .25
            wOVVO[sl] += _ein('jbcd,kd->jbck', OVVV, t1b)
            if not direct:
                wVVVO[..., sl] -= OVVV.transpose(3, 2, 1, 0) * .5
                wVVVO += _ein('jacd,kjbd->cabk', OVVV, t2bb[:, sl])
                wVVvo += _ein('JACD,kJbD->CAbk', OVVV, t2ab[:, sl])
            OVVV = None
    if nvira > 0 and noccb > 0:
        for p0, p1 in lib.prange(0, noccb, _oblk(noccb, nvirb, nvira)):
            OVvv = ints.ovvv(1, 0, p0, p1)
            sl = slice(p0, p1)
            v1a += _ein('JCba,JC->ba', OVvv, t1b[sl])
            v5a += _ein('KDbc,jKcD->bj', OVvv, t2ab[:, sl])
            wOOvo[sl] += _ein('IDcb,kJbD->IJck', OVvv, tauab)
            wOVvo[sl] += _ein('JBcd,kd->JBck', OVvv, t1a)
            wOvvO[sl] -= _ein('JDcb,KD->JbcK', OVvv, t1b)
            if not direct:
                wvvVO[..., sl] -= OVvv.transpose(3, 2, 1, 0)
                wvvvo -= _ein('KDca,jKbD->cabj', OVvv, t2ab[:, sl])
                wvvVO -= _ein('KDca,JKBD->caBJ', OVvv, t2bb[:, sl])
                wVVvo += _ein('KAcd,jKdB->BAcj', OVvv, t2ab[:, sl])
            OVvv = None
    if nvirb > 0 and nocca > 0:
        for p0, p1 in lib.prange(0, nocca, _oblk(nocca, nvira, nvirb)):
            ovVV = ints.ovvv(0, 1, p0, p1)
            sl = slice(p0, p1)
            v1b += _ein('jcBA,jc->BA', ovVV, t1a[sl])
            v5b += _ein('kdBC,kJdC->BJ', ovVV, t2ab[sl])
            wooVO[sl] += _ein('idCB,jKdB->ijCK', ovVV, tauab)
            wovVO[sl] += _ein('jbCD,KD->jbCK', ovVV, t1b)
            woVVo[sl] -= _ein('jdCB,kd->jBCk', ovVV, t1a)
            if not direct:
                wVVvo[..., sl] -= ovVV.transpose(3, 2, 1, 0)
                wVVVO -= _ein('kdCA,kJdB->CABJ', ovVV, t2ab[sl])
                wVVvo -= _ein('kdCA,jkbd->CAbj', ovVV, t2aa[:, sl])
                wvvVO += _ein('kaCD,kJbD->baCJ', ovVV, t2ab[sl])
            ovVV = None

    w3a += v5a
    w3b += v5b
    w3a += _ein('cb,jb->cj', v1a, t1a)
    w3b += _ein('cb,jb->cj', v1b, t1b)
    w3a -= _ein('jk,jb->bk', v2a, t1a)
    w3b -= _ein('jk,jb->bk', v2b, t1b)

    imds = _Imds()
    for k, x in dict(woooo=woooo, wOOOO=wOOOO, wooOO=wooOO, wovvo=wovvo,
                     wOVVO=wOVVO, wovVO=wovVO, wOVvo=wOVvo, woVVo=woVVo,
                     wOvvO=wOvvO, woovo=woovo, wOOVO=wOOVO, wOOvo=wOOvo,
                     wooVO=wooVO, v4=v4, wvvvo=wvvvo, wVVVO=wVVVO,
                     wVVvo=wVVvo, wvvVO=wvvVO, v1a=v1a, v1b=v1b, v2a=v2a,
                     v2b=v2b,
                     w3a=w3a, w3b=w3b).items():
        setattr(imds, k, x)
    return imds


def update_lambda(mycc, t1, t2, l1, l2, eris, imds, source=None, *,
                  linear=False, ladders=None):
    """PySCF ``uccsd_lambda.update_lambda`` on the device. ``source``
    ((s1a, s1b), (s2aa, s2ab, s2bb)) is added to the residuals before the
    division by the denominators (for the (T) Lagrangian).

    With linear=True return the homogeneous, unpreconditioned transpose
    Jacobian for EE. Keep the Fock diagonals and drop the constant
    derivative of the energy. Optional batched ladders are consumed
    in place, in aa, ab, bb order.
    """
    if linear and source is not None:
        raise ValueError('a homogeneous Lambda action cannot have a source')
    ints = eris.ints
    t1a, t1b = t1
    t2aa, t2ab, t2bb = t2
    l1a, l1b = l1
    l2aa, l2ab, l2bb = l2
    nocca, nvira = t1a.shape
    noccb, nvirb = t1b.shape
    u1a = cp.zeros_like(l1a)
    u1b = cp.zeros_like(l1b)
    u2aa = cp.zeros_like(l2aa)
    u2ab = cp.zeros_like(l2ab)
    u2bb = cp.zeros_like(l2bb)
    mo_ea_o = eris.mo_energy[0][:nocca]
    mo_ea_v = eris.mo_energy[0][nocca:]
    mo_eb_o = eris.mo_energy[1][:noccb]
    mo_eb_v = eris.mo_energy[1][noccb:]

    fova = eris.focka[:nocca, nocca:]
    fovb = eris.fockb[:noccb, noccb:]
    if linear:
        v1a, v1b, v2a, v2b = imds.v1a, imds.v1b, imds.v2a, imds.v2b
    else:
        v1a = imds.v1a - cp.diag(mo_ea_v)
        v1b = imds.v1b - cp.diag(mo_eb_v)
        v2a = imds.v2a - cp.diag(mo_ea_o)
        v2b = imds.v2b - cp.diag(mo_eb_o)

    mvv = _ein('klca,klcb->ba', l2aa, t2aa) * .5
    mvv += _ein('lKaC,lKbC->ba', l2ab, t2ab)
    mVV = _ein('klca,klcb->ba', l2bb, t2bb) * .5
    mVV += _ein('kLcA,kLcB->BA', l2ab, t2ab)
    moo = _ein('kicd,kjcd->ij', l2aa, t2aa) * .5
    moo += _ein('iKdC,jKdC->ij', l2ab, t2ab)
    mOO = _ein('kicd,kjcd->ij', l2bb, t2bb) * .5
    mOO += _ein('kIcD,kJcD->IJ', l2ab, t2ab)

    if ladders is None:
        m3aa = ints.ladder(l2aa, 0, 0)
        m3ab = ints.ladder(l2ab, 0, 1)
        m3bb = ints.ladder(l2bb, 1, 1)
    else:
        m3aa, m3ab, m3bb = ladders
    m3aa += _ein('klab,ikjl->ijab', l2aa, imds.woooo)
    m3bb += _ein('klab,ikjl->ijab', l2bb, imds.wOOOO)
    m3ab += _ein('kLaB,ikJL->iJaB', l2ab, imds.wooOO)

    ovov = eris.ovov
    ovov = ovov - ovov.transpose(0, 3, 2, 1)
    OVOV = eris.OVOV
    OVOV = OVOV - OVOV.transpose(0, 3, 2, 1)
    ovOV = eris.ovOV
    # u1 -= l2 . W_vvvo without W_vvvo: its pieces that hold an o v^3 block
    # are contracted with l2 in the slice loops below through these o^2 v^2
    # intermediates; the others follow the m3 tau terms
    direct = imds.v4 is not None
    wa = cp.zeros_like(l1a)
    wb = cp.zeros_like(l1b)
    if direct:
        z_ovvv = _ein('ikcb,kjbd->ijcd', l2aa, t2aa)
        z_ovvv += _ein('iKcB,jKdB->ijcd', l2ab, t2ab)
        z_OVvv = _ein('ijcb,jKbD->iKcD', l2aa, t2ab)
        z_OVvv += _ein('iJcB,JKBD->iKcD', l2ab, t2bb)
        z_ovVV = _ein('iJbC,kJbD->ikCD', l2ab, t2ab)
        z_OVVV = _ein('ikcb,kjbd->ijcd', l2bb, t2bb)
        z_OVVV += _ein('kIbC,kJbD->IJCD', l2ab, t2ab)
        z_ovVVb = _ein('IJCB,kJdB->IkCd', l2bb, t2ab)
        z_ovVVb += _ein('jIbC,jkbd->IkCd', l2ab, t2aa)
        z_OVvvb = _ein('jIcB,jKdB->IKcd', l2ab, t2ab)
    mvv1 = _ein('jc,jb->bc', l1a, t1a) + mvv
    mVV1 = _ein('jc,jb->bc', l1b, t1b) + mVV
    moo1 = _ein('ic,kc->ik', l1a, t1a) + moo
    mOO1 = _ein('ic,kc->ik', l1b, t1b) + mOO
    if nvira > 0 and nocca > 0:
        tl = _ein('ijcd,kd->ijck', l2aa, t1a)
        tmp = _ein('kiab,jk->ijab', l2aa, v2a)
        tmp -= _ein('ik,kajb->ijab', moo1, ovov)
        for p0, p1 in lib.prange(0, nocca, _oblk(nocca, nvira, nvira)):
            ovvv = ints.ovvv(0, 0, p0, p1)
            ovvv = ovvv - ovvv.transpose(0, 3, 2, 1)
            sl = slice(p0, p1)
            m3aa -= _ein('kbca,ijck->ijab', ovvv, tl[..., sl])
            if direct:
                wa -= .5 * _ein('ikbc,kcab->ia', l2aa[:, sl], ovvv)
                wa += _ein('ijcd,jacd->ia', z_ovvv[:, sl], ovvv)
            tmp[sl] += _ein('ic,jbca->jiba', l1a, ovvv)
            u1a[sl] += _ein('iacb,bc->ia', ovvv, mvv1)
            ovvv = None
        u2aa += tmp - tmp.transpose(1, 0, 2, 3)
        tl = tmp = None

    if nvirb > 0 and noccb > 0:
        tl = _ein('ijcd,kd->ijck', l2bb, t1b)
        tmp = _ein('kiab,jk->ijab', l2bb, v2b)
        tmp -= _ein('ik,kajb->ijab', mOO1, OVOV)
        for p0, p1 in lib.prange(0, noccb, _oblk(noccb, nvirb, nvirb)):
            OVVV = ints.ovvv(1, 1, p0, p1)
            OVVV = OVVV - OVVV.transpose(0, 3, 2, 1)
            sl = slice(p0, p1)
            m3bb -= _ein('kbca,ijck->ijab', OVVV, tl[..., sl])
            if direct:
                wb -= .5 * _ein('ikbc,kcab->ia', l2bb[:, sl], OVVV)
                wb += _ein('ijcd,jacd->ia', z_OVVV[:, sl], OVVV)
            tmp[sl] += _ein('ic,jbca->jiba', l1b, OVVV)
            u1b[sl] += _ein('iaCB,BC->ia', OVVV, mVV1)
            OVVV = None
        u2bb += tmp - tmp.transpose(1, 0, 2, 3)
        tl = tmp = None

    if nvira > 0 and noccb > 0:
        tl = _ein('iJcD,KD->iJcK', l2ab, t1b)
        tmp = -_ein('kIaB,jk->IjaB', l2ab, v2a)
        tmp -= _ein('IK,jaKB->IjaB', mOO1, ovOV)
        for p0, p1 in lib.prange(0, noccb, _oblk(noccb, nvirb, nvira)):
            OVvv = ints.ovvv(1, 0, p0, p1)
            sl = slice(p0, p1)
            m3ab -= _ein('KBca,iJcK->iJaB', OVvv, tl[..., sl])
            if direct:
                wa -= _ein('iKbC,KCab->ia', l2ab[:, sl], OVvv)
                wa -= _ein('iKcD,KDca->ia', z_OVvv[:, sl], OVvv)
                wb += _ein('IKcd,KAcd->IA', z_OVvvb[:, sl], OVvv)
            tmp[sl] += _ein('ic,JAcb->JibA', l1a, OVvv)
            u1b[sl] += _ein('iacb,bc->ia', OVvv, mvv1)
            OVvv = None
        u2ab += tmp.transpose(1, 0, 2, 3)
        tl = tmp = None

    if nvirb > 0 and nocca > 0:
        tl = _ein('iJdC,kd->iJCk', l2ab, t1a)
        tmp = -_ein('iKaB,JK->iJaB', l2ab, v2b)
        tmp -= _ein('ik,kaJB->iJaB', moo1, ovOV)
        for p0, p1 in lib.prange(0, nocca, _oblk(nocca, nvira, nvirb)):
            ovVV = ints.ovvv(0, 1, p0, p1)
            sl = slice(p0, p1)
            m3ab -= _ein('kaCB,iJCk->iJaB', ovVV, tl[..., sl])
            if direct:
                wb -= _ein('kIbC,kbAC->IA', l2ab[sl], ovVV)
                wb -= _ein('IkCd,kdCA->IA', z_ovVVb[:, sl], ovVV)
                wa += _ein('ikCD,kaCD->ia', z_ovVV[:, sl], ovVV)
            tmp[sl] += _ein('IC,jbCA->jIbA', l1b, ovVV)
            u1a[sl] += _ein('iaCB,BC->ia', ovVV, mVV1)
            ovVV = None
        u2ab += tmp
        tl = tmp = None
    if direct:
        z_ovvv = z_OVvv = z_ovVV = z_OVVV = z_ovVVb = z_OVvvb = None

    ovoo = eris.ovoo
    ovoo = ovoo - ovoo.transpose(2, 1, 0, 3)
    OVOO = eris.OVOO
    OVOO = OVOO - OVOO.transpose(2, 1, 0, 3)
    OVoo = eris.OVoo
    ovOO = eris.ovOO
    tauaa, tauab, taubb = make_tau(t2, t1, t1)
    tmp = _ein('ijcd,klcd->ijkl', l2aa, tauaa)
    m3aa += _ein('kalb,ijkl->ijab', ovov, tmp) * .25
    if direct:
        wa += .25 * _ein('ikjl,lajk->ia', tmp, ovoo)
    tmp = _ein('ijcd,klcd->ijkl', l2bb, taubb)
    m3bb += _ein('kalb,ijkl->ijab', OVOV, tmp) * .25
    if direct:
        wb += .25 * _ein('ikjl,lajk->ia', tmp, OVOO)
    tmp = _ein('iJcD,kLcD->iJkL', l2ab, tauab)
    m3ab += _ein('kaLB,iJkL->iJaB', ovOV, tmp) * .5
    if direct:
        wa -= _ein('iKlJ,laJK->ia', tmp, ovOO)
        wb -= _ein('kIjL,LAjk->IA', tmp, OVoo)
    tmp = _ein('iJdC,lKdC->iJKl', l2ab, tauab)
    m3ab += _ein('laKB,iJKl->iJaB', ovOV, tmp) * .5
    tmp = tauaa = tauab = taubb = None

    u1a += _ein('ijab,jb->ia', m3aa, t1a)
    u1a += _ein('iJaB,JB->ia', m3ab, t1b)
    u1b += _ein('IJAB,JB->IA', m3bb, t1b)
    u1b += _ein('jIbA,jb->IA', m3ab, t1a)

    u2aa += m3aa
    u2bb += m3bb
    u2ab += m3ab
    m3aa = m3ab = m3bb = None
    if not linear:
        u2aa += ovov.transpose(0, 2, 1, 3)
        u2bb += OVOV.transpose(0, 2, 1, 3)
        u2ab += ovOV.transpose(0, 2, 1, 3)

    fov1 = fova + _ein('kcjb,kc->jb', ovov, t1a)
    fov1 += _ein('jbKC,KC->jb', ovOV, t1b)
    tmp = _ein('ia,jb->ijab', l1a, fov1)
    tmp += _ein('kica,jbck->ijab', l2aa, imds.wovvo)
    tmp += _ein('iKaC,jbCK->ijab', l2ab, imds.wovVO)
    tmp = tmp - tmp.transpose(1, 0, 2, 3)
    u2aa += tmp - tmp.transpose(0, 1, 3, 2)

    fov1 = fovb + _ein('kcjb,kc->jb', OVOV, t1b)
    fov1 += _ein('kcJB,kc->JB', ovOV, t1a)
    tmp = _ein('ia,jb->ijab', l1b, fov1)
    tmp += _ein('kica,jbck->ijab', l2bb, imds.wOVVO)
    tmp += _ein('kIcA,JBck->IJAB', l2ab, imds.wOVvo)
    tmp = tmp - tmp.transpose(1, 0, 2, 3)
    u2bb += tmp - tmp.transpose(0, 1, 3, 2)
    tmp = None

    fov1 = fovb + _ein('kcjb,kc->jb', OVOV, t1b)
    fov1 += _ein('kcJB,kc->JB', ovOV, t1a)
    u2ab += _ein('ia,JB->iJaB', l1a, fov1)
    u2ab += _ein('iKaC,JBCK->iJaB', l2ab, imds.wOVVO)
    u2ab += _ein('kica,JBck->iJaB', l2aa, imds.wOVvo)
    u2ab += _ein('kIaC,jBCk->jIaB', l2ab, imds.woVVo)
    u2ab += _ein('iKcA,JbcK->iJbA', l2ab, imds.wOvvO)
    fov1 = fova + _ein('kcjb,kc->jb', ovov, t1a)
    fov1 += _ein('jbKC,KC->jb', ovOV, t1b)
    u2ab += _ein('ia,jb->jiba', l1b, fov1)
    u2ab += _ein('kIcA,jbck->jIbA', l2ab, imds.wovvo)
    u2ab += _ein('KICA,jbCK->jIbA', l2bb, imds.wovVO)

    tmp = _ein('ka,jbik->ijab', l1a, ovoo)
    tmp += _ein('ijca,cb->ijab', l2aa, v1a)
    tmp += _ein('ca,icjb->ijab', mvv1, ovov)
    u2aa -= tmp - tmp.transpose(0, 1, 3, 2)
    tmp = _ein('ka,jbik->ijab', l1b, OVOO)
    tmp += _ein('ijca,cb->ijab', l2bb, v1b)
    tmp += _ein('ca,icjb->ijab', mVV1, OVOV)
    u2bb -= tmp - tmp.transpose(0, 1, 3, 2)
    tmp = None
    u2ab -= _ein('ka,JBik->iJaB', l1a, OVoo)
    u2ab += _ein('iJaC,CB->iJaB', l2ab, v1b)
    u2ab -= _ein('ca,icJB->iJaB', mvv1, ovOV)
    u2ab -= _ein('KA,ibJK->iJbA', l1b, ovOO)
    u2ab += _ein('iJcA,cb->iJbA', l2ab, v1a)
    u2ab -= _ein('CA,ibJC->iJbA', mVV1, ovOV)

    if not linear:
        u1a += fova
        u1b += fovb
    u1a += _ein('ib,ba->ia', l1a, v1a)
    u1a -= _ein('ja,ij->ia', l1a, v2a)
    u1b += _ein('ib,ba->ia', l1b, v1b)
    u1b -= _ein('ja,ij->ia', l1b, v2b)

    u1a += _ein('jb,iabj->ia', l1a, eris.ovvo)
    u1a -= _ein('jb,ijba->ia', l1a, eris.oovv)
    u1a += _ein('JB,iaBJ->ia', l1b, eris.ovVO)
    u1b += _ein('jb,iabj->ia', l1b, eris.OVVO)
    u1b -= _ein('jb,ijba->ia', l1b, eris.OOVV)
    u1b += _ein('jb,iabj->ia', l1a, eris.OVvo)

    u1a -= _ein('kjca,ijck->ia', l2aa, imds.woovo)
    u1a -= _ein('jKaC,ijCK->ia', l2ab, imds.wooVO)
    u1b -= _ein('kjca,ijck->ia', l2bb, imds.wOOVO)
    u1b -= _ein('kJcA,IJck->IA', l2ab, imds.wOOvo)

    if direct:
        v4 = imds.v4
        x1 = _ein('ikbc,jb->ikjc', l2aa, t1a)
        wa += _ein('ikjc,jack->ia', x1, v4['ovvo'])
        x1 = _ein('ikbc,jb->ikjc', l2bb, t1b)
        wb += _ein('ikjc,jack->ia', x1, v4['OVVO'])
        x1 = _ein('iKbC,jb->iKjC', l2ab, t1a)
        wa += _ein('iKjC,jaCK->ia', x1, v4['ovVO'])
        wb -= _ein('kIjC,jACk->IA', x1, v4['oVVo'])
        x1 = _ein('iKcB,JB->iKcJ', l2ab, t1b)
        wa -= _ein('iKcJ,JacK->ia', x1, v4['OvvO'])
        wb += _ein('kIcJ,JAck->IA', x1, v4['OVvo'])
        x1 = None
    else:
        wa += _ein('ikbc,back->ia', l2aa, imds.wvvvo)
        wa += _ein('iKbC,baCK->ia', l2ab, imds.wvvVO)
        wb += _ein('IKBC,BACK->IA', l2bb, imds.wVVVO)
        wb += _ein('kIcB,BAck->IA', l2ab, imds.wVVvo)
    u1a -= wa
    u1b -= wb
    wa = wb = None

    u1a += _ein('jiba,bj->ia', l2aa, imds.w3a)
    u1a += _ein('iJaB,BJ->ia', l2ab, imds.w3b)
    u1b += _ein('JIBA,BJ->IA', l2bb, imds.w3b)
    u1b += _ein('jIbA,bj->IA', l2ab, imds.w3a)

    tmpa = _ein('kc,kjcb->jb', l1a, t2aa)
    if not linear:
        tmpa += t1a
    tmpa += _ein('KC,jKbC->jb', l1b, t2ab)
    tmpa -= _ein('bd,jd->jb', mvv1, t1a)
    tmpa -= _ein('lj,lb->jb', moo, t1a)
    tmpb = _ein('kc,kjcb->jb', l1b, t2bb)
    if not linear:
        tmpb += t1b
    tmpb += _ein('kc,kJcB->JB', l1a, t2ab)
    tmpb -= _ein('bd,jd->jb', mVV1, t1b)
    tmpb -= _ein('lj,lb->jb', mOO, t1b)
    u1a += _ein('jbia,jb->ia', ovov, tmpa)
    u1a += _ein('iaJB,JB->ia', ovOV, tmpb)
    u1b += _ein('jbia,jb->ia', OVOV, tmpb)
    u1b += _ein('jbIA,jb->IA', ovOV, tmpa)

    u1a -= _ein('iajk,kj->ia', ovoo, moo1)
    u1a -= _ein('iaJK,KJ->ia', ovOO, mOO1)
    u1b -= _ein('iajk,kj->ia', OVOO, mOO1)
    u1b -= _ein('IAjk,kj->IA', OVoo, moo1)

    tmp = fova - _ein('kbja,jb->ka', ovov, t1a)
    tmp += _ein('kaJB,JB->ka', ovOV, t1b)
    u1a -= _ein('ik,ka->ia', moo, tmp)
    u1a -= _ein('ca,ic->ia', mvv, tmp)
    tmp = fovb - _ein('kbja,jb->ka', OVOV, t1b)
    tmp += _ein('jbKA,jb->KA', ovOV, t1a)
    u1b -= _ein('ik,ka->ia', mOO, tmp)
    u1b -= _ein('ca,ic->ia', mVV, tmp)

    if linear:
        return (u1a, u1b), (u2aa, u2ab, u2bb)
    if source is not None:
        (s1a, s1b), (s2aa, s2ab, s2bb) = source
        u1a += s1a
        u1b += s1b
        u2aa += s2aa
        u2ab += s2ab
        u2bb += s2bb
    eia = mo_ea_o[:, None] - mo_ea_v[None]
    eIA = mo_eb_o[:, None] - mo_eb_v[None]
    u1a /= eia
    u1b /= eIA
    u2aa /= eia[:, None, :, None] + eia[None, :, None, :]
    u2ab /= eia[:, None, :, None] + eIA[None, :, None, :]
    u2bb /= eIA[:, None, :, None] + eIA[None, :, None, :]
    return (u1a, u1b), (u2aa, u2ab, u2bb)


def solve_lambda(mycc, eris, t1, t2, l1=None, l2=None, max_cycle=50,
                 tol=1e-8, verbose=None, source=None):
    """PySCF's ``ccsd_lambda.kernel`` on the device: l = t to start, DIIS
    on every iteration, converged when norm(l_new - l) < tol. Returns
    (converged, l1, l2) with device arrays."""
    from gpu4pyscf.lib.diis import DIIS
    log = logger.new_logger(mycc, verbose)
    t1 = tuple(cp.asarray(x) for x in t1)
    t2 = tuple(cp.asarray(x) for x in t2)
    if l1 is None:
        l1 = t1
    if l2 is None:
        l2 = t2
    l1 = tuple(cp.asarray(x) for x in l1)
    l2 = tuple(cp.asarray(x) for x in l2)
    t0 = time.perf_counter()
    imds = make_intermediates(mycc, t1, t2, eris)
    cp.cuda.Stream.null.synchronize()
    log.info('UCCSD lambda intermediates  (%.2f s)', time.perf_counter() - t0)
    nocca, noccb, nvira, nvirb = t2[1].shape
    pk = _Pack(nocca, noccb, nvira, nvirb)
    space = getattr(mycc, 'diis_space', 6)
    nvec = pk.pack(l1, l2).size
    adiis = DIIS(incore=2 * space * 8 * nvec < .2 * _avail())
    adiis.space = space
    conv = False
    it = -1
    for it in range(max_cycle):
        t0 = time.perf_counter()
        l1new, l2new = update_lambda(mycc, t1, t2, l1, l2, eris, imds,
                                     source)
        vnew = pk.pack(l1new, l2new)
        normt = float(cp.linalg.norm(vnew - pk.pack(l1, l2)))
        l1 = l2 = l1new = l2new = None
        if mycc.diis and it >= mycc.diis_start_cycle:
            vnew = adiis.update(vnew)
        l1, l2 = pk.unpack(vnew)
        vnew = None
        cp.cuda.Stream.null.synchronize()
        log.info('cycle = %d  norm(lambda1,lambda2) = %.6g  (%.2f s)',
                 it + 1, normt, time.perf_counter() - t0)
        if normt < tol:
            conv = True
            break
    STATS['lambda_cycles'] = it + 1
    return conv, l1, l2


# ------------------------------------------------------------ densities
def gamma1(t1, t2, l1, l2, tri=None, *, symmetrize=True):
    """The response 1-RDMs (alpha, beta) over the active MOs, without the
    reference: PySCF's ``uccsd_rdm._gamma1_intermediates`` and
    ``_make_rdm1(with_frozen=False, with_mf=False)``. ``tri``
    (``dfuccsd_t_grad.lagrangian``) adds the (T) increments of
    ``uccsd_t_rdm._gamma1_intermediates(for_grad=True)``: the full oo and
    vv blocks (doo -= goo, dvv += gvv) and dvo += gvo. For CCSD
    transition densities keep the raw blocks with symmetrize=False."""
    if not symmetrize and tri is not None:
        raise ValueError('unsymmetrized densities require plain CCSD')
    t1a, t1b = t1
    t2aa, t2ab, t2bb = t2
    l1a, l1b = l1
    l2aa, l2ab, l2bb = l2
    tmpA = _ein('imef,jmef->ij', l2ab, t2ab)
    tmpA += _ein('imef,jmef->ij', l2aa, t2aa) * .5
    tmpB = _ein('mief,mjef->ij', l2ab, t2ab)
    tmpB += _ein('imef,jmef->ij', l2bb, t2bb) * .5
    tmpC = _ein('mnae,mnbe->ab', t2ab, l2ab)
    tmpC += _ein('mnae,mnbe->ab', t2aa, l2aa) * .5
    tmpD = _ein('mnea,mneb->ab', t2ab, l2ab)
    tmpD += _ein('mnae,mnbe->ab', t2bb, l2bb) * .5
    dooa = -_ein('ie,je->ij', l1a, t1a) - tmpA
    doob = -_ein('ie,je->ij', l1b, t1b) - tmpB
    dvva = _ein('ma,mb->ab', t1a, l1a) + tmpC
    dvvb = _ein('ma,mb->ab', t1b, l1b) + tmpD
    xt2a = tmpC + _ein('ma,me->ae', t1a, l1a)
    xt2b = tmpD + _ein('ma,me->ae', t1b, l1b)
    dvoa = _ein('imae,me->ai', t2aa, l1a)
    dvoa += _ein('imae,me->ai', t2ab, l1b)
    dvoa -= _ein('mi,ma->ai', tmpA, t1a)
    dvoa -= _ein('ie,ae->ai', t1a, xt2a)
    dvoa += t1a.T
    dvob = _ein('imae,me->ai', t2bb, l1b)
    dvob += _ein('miea,me->ai', t2ab, l1a)
    dvob -= _ein('mi,ma->ai', tmpB, t1b)
    dvob -= _ein('ie,ae->ai', t1b, xt2b)
    dvob += t1b.T
    out = []
    for doo, dov, dvo, dvv in ((dooa, l1a, dvoa, dvva),
                               (doob, l1b, dvob, dvvb)):
        no, nv = dov.shape
        d = cp.empty((no + nv, no + nv))
        if symmetrize:
            d[:no, :no] = .5 * (doo + doo.T)
            d[:no, no:] = .5 * (dov + dvo.T)
            d[no:, :no] = d[:no, no:].T
            d[no:, no:] = .5 * (dvv + dvv.T)
        else:
            d[:no, :no], d[:no, no:] = doo, dov
            d[no:, :no], d[no:, no:] = dvo, dvv
        out.append(d)
    if tri is not None:
        for s, d in enumerate(out):
            no = tri['goo'][s].shape[0]
            goo, gvv, gvo = tri['goo'][s], tri['gvv'][s], tri['gvo'][s]
            d[:no, :no] -= .5 * (goo + goo.T)
            d[:no, no:] += .5 * gvo.T
            d[no:, :no] += .5 * gvo
            d[no:, no:] += .5 * (gvv + gvv.T)
    return out


class _Acc:
    """g^P_s,pq = sum_{s' rs} D^{s s'}_pqrs c^P_{s' rs} accumulated block by
    block: D^{s1 s2}[X, Y, Z, W] = blk adds blk . c_s2[Z, W] to g_s1[X, Y]
    and, for s1 != s2, blk^T . c_s1[X, Y] to g_s2[Z, W]. D is PySCF's 2-RDM
    before its final transpose(1, 0, 3, 2); since D_pqrs = D_qpsr and c is
    symmetric, that order is immaterial once g is symmetrised."""

    def __init__(self, c, nocc):
        self.c = c
        self.naux = c[0].shape[-1]
        self.sl = [{'o': slice(0, no), 'v': slice(no, c[s].shape[0])}
                   for s, no in enumerate(nocc)]
        self.g = [cp.zeros_like(x) for x in c]
        self._cb = {}

    def cblk(self, s, xy):
        k = (s, xy)
        if k not in self._cb:
            sl = self.sl[s]
            self._cb[k] = cp.ascontiguousarray(
                self.c[s][sl[xy[0]], sl[xy[1]]]).reshape(-1, self.naux)
        return self._cb[k]

    def _c(self, s, xy, slx, sly, sliced):
        if not sliced:
            return self.cblk(s, xy)
        return cp.ascontiguousarray(self.c[s][slx, sly]).reshape(
            -1, self.naux)

    def put(self, s1, s2, cls, blk, osl=None):
        """cls: the four orbital classes, e.g. 'ovov'. ``osl`` = (i0, i1):
        the block holds only occupied rows i0:i1 of its (single) 'o'
        index."""
        n1, n2, n3, n4 = blk.shape
        if blk.size == 0:
            return
        spin = (s1, s1, s2, s2)
        sls = [slice(*osl) if (osl is not None and x == 'o')
               else self.sl[spin[k]][x] for k, x in enumerate(cls)]
        cut = [osl is not None and 'o' in cls[:2],
               osl is not None and 'o' in cls[2:]]
        b = cp.ascontiguousarray(blk).reshape(n1 * n2, n3 * n4)
        self.g[s1][sls[0], sls[1]] += (
            b @ self._c(s2, cls[2:], sls[2], sls[3], cut[1])).reshape(
                n1, n2, self.naux)
        if s1 != s2:
            self.g[s2][sls[2], sls[3]] += (
                b.T @ self._c(s1, cls[:2], sls[0], sls[1], cut[0])).reshape(
                    n3, n4, self.naux)

    def add(self, s, xy, h):
        sl = self.sl[s]
        self.g[s][sl[xy[0]], sl[xy[1]]] += h


def _vblk(nv, per):
    """slices of a virtual index, each at most ~5% of the free memory."""
    return max(1, int(min(nv, .05 * _avail() / max(1, 8 * per))))


def _ovvv_blk(no, per):
    """occupied rows per o v^3 density slice (about five slice-sized
    arrays live at once), within ~10% of the free memory"""
    return max(1, int(min(no, .1 * _avail() / max(1, 5 * 8 * per))))


def gamma_P(t1, t2, l1, l2, c, tri=None):
    """(g_a, g_b), g^P_s,pq = sum_{s' rs} Gamma^{s s'}_pqrs c^P_{s' rs} over
    the active MOs (n_s, n_s, naux), from PySCF's
    ``uccsd_rdm._gamma2_outcore`` without forming the 2-RDM.

    The o^2 v^2 and smaller blocks are built whole and contracted. The v^4
    blocks (gvvvv, gvVvV, gVVVV) are built in slices of their first
    virtual and contracted at once. The o v^3 blocks (govvv, ...) are
    built in slices of their occupied index, their v^4 terms rewritten as
    o^3 v^3 contractions of tau with l2 . t1. Gamma excludes the separable
    (reference and 1-RDM) part: E_corr = sum_s f_s . gamma_s +
    1/2 sum_s (pq|P)_s . g_s.

    ``tri`` (``dfuccsd_t_grad.lagrangian``) adds the (T) increments of
    ``uccsd_t_rdm._gamma2_intermediates``: dovov-type blocks
    (pair-symmetrised; PySCF adds them unsymmetrised, which changes no
    energy but would change the three-index derivative terms) and
    dooov-type blocks before their contraction, the o v^3 ones already
    contracted with c (``h``, ``u``)."""
    t1a, t1b = t1
    t2aa, t2ab, t2bb = t2
    l1a, l1b = l1
    l2aa, l2ab, l2bb = l2
    nocca, nvira = t1a.shape
    noccb, nvirb = t1b.shape
    acc = _Acc(c, (nocca, noccb))
    put = acc.put

    tauaa = t2aa + _ein('ia,jb->ijab', 2 * t1a, t1a)
    tauab = t2ab + _ein('ia,jb->ijab', t1a, t1b)
    taubb = t2bb + _ein('ia,jb->ijab', 2 * t1b, t1b)
    miajb = _ein('ikac,kjcb->iajb', l2aa, t2aa)
    miajb += _ein('ikac,jkbc->iajb', l2ab, t2ab)
    miaJB = _ein('ikac,kjcb->iajb', l2aa, t2ab)
    miaJB += _ein('ikac,kjcb->iajb', l2ab, t2bb)
    mIAjb = _ein('kica,jkbc->iajb', l2bb, t2ab)
    mIAjb += _ein('kica,kjcb->iajb', l2ab, t2aa)
    mIAJB = _ein('ikac,kjcb->iajb', l2bb, t2bb)
    mIAJB += _ein('kica,kjcb->iajb', l2ab, t2ab)
    miAjB = _ein('ikca,jkcb->iajb', l2ab, t2ab)
    mIaJb = _ein('kiac,kjbc->iajb', l2ab, t2ab)

    # ---- goovv, goOvV, gOOVV -> dovov, dovOV, dOVOV
    goovv = (l2aa + tauaa) * .25
    goOvV = (l2ab + tauab) * .5
    gOOVV = (l2bb + taubb) * .25
    tmpa = _ein('kc,kica->ia', l1a, t2aa)
    tmpa += _ein('kc,ikac->ia', l1b, t2ab)
    tmpb = _ein('kc,kica->ia', l1b, t2bb)
    tmpb += _ein('kc,kica->ia', l1a, t2ab)
    goovv += _ein('ia,jb->ijab', tmpa, t1a)
    goOvV += _ein('ia,jb->ijab', tmpa, t1b) * .5
    goOvV += _ein('ia,jb->jiba', tmpb, t1a) * .5
    gOOVV += _ein('ia,jb->ijab', tmpb, t1b)
    tmpa = _ein('kc,kb->cb', l1a, t1a)
    tmpb = _ein('kc,kb->cb', l1b, t1b)
    goovv += _ein('cb,ijca->ijab', tmpa, t2aa) * .5
    goOvV -= _ein('cb,ijac->ijab', tmpb, t2ab) * .5
    goOvV -= _ein('cb,jica->jiba', tmpa, t2ab) * .5
    gOOVV += _ein('cb,ijca->ijab', tmpb, t2bb) * .5
    tmpa = _ein('kc,jc->kj', l1a, t1a)
    tmpb = _ein('kc,jc->kj', l1b, t1b)
    goovv += _ein('kiab,kj->ijab', tauaa, tmpa) * .5
    goOvV -= _ein('ikab,kj->ijab', tauab, tmpb) * .5
    goOvV -= _ein('kiba,kj->jiba', tauab, tmpa) * .5
    gOOVV += _ein('kiab,kj->ijab', taubb, tmpb) * .5
    tmpa = _ein('ldjd->lj', miajb)
    tmpa += _ein('ldjd->lj', miAjB)
    tmpb = _ein('ldjd->lj', mIAJB)
    tmpb += _ein('ldjd->lj', mIaJb)
    goovv -= _ein('lj,liba->ijab', tmpa, tauaa) * .25
    goOvV -= _ein('lj,ilab->ijab', tmpb, tauab) * .25
    goOvV -= _ein('lj,liba->jiba', tmpa, tauab) * .25
    gOOVV -= _ein('lj,liba->ijab', tmpb, taubb) * .25
    tmpa = _ein('ldlb->db', miajb)
    tmpa += _ein('ldlb->db', mIaJb)
    tmpb = _ein('ldlb->db', mIAJB)
    tmpb += _ein('ldlb->db', miAjB)
    goovv -= _ein('db,jida->ijab', tmpa, tauaa) * .25
    goOvV -= _ein('db,ijad->ijab', tmpb, tauab) * .25
    goOvV -= _ein('db,jida->jiba', tmpa, tauab) * .25
    gOOVV -= _ein('db,jida->ijab', tmpb, taubb) * .25
    goovv -= _ein('ldia,ljbd->ijab', miajb, tauaa) * .5
    goovv += _ein('LDia,jLbD->ijab', mIAjb, t2ab) * .5
    gOOVV -= _ein('ldia,ljbd->ijab', mIAJB, taubb) * .5
    gOOVV += _ein('ldia,ljdb->ijab', miaJB, t2ab) * .5
    goOvV -= _ein('LDia,LJBD->iJaB', mIAjb, taubb) * .25
    goOvV += _ein('ldia,lJdB->iJaB', miajb, t2ab) * .25
    goOvV -= _ein('ldIA,ljbd->jIbA', miaJB, tauaa) * .25
    goOvV += _ein('LDIA,jLbD->jIbA', mIAJB, t2ab) * .25
    goOvV += _ein('lDiA,lJbD->iJbA', miAjB, tauab) * .5
    goOvV += _ein('LdIa,jd,LB->jIaB', mIaJb, t1a, t1b) * .5
    tmpaa = _ein('klcd,ijcd->ijkl', l2aa, tauaa) * .25 ** 2
    tmpbb = _ein('klcd,ijcd->ijkl', l2bb, taubb) * .25 ** 2
    tmpabab = _ein('kLcD,iJcD->iJkL', l2ab, tauab) * .5
    goovv += _ein('ijkl,klab->ijab', tmpaa, tauaa)
    goOvV += _ein('ijkl,klab->ijab', tmpabab, tauab)
    gOOVV += _ein('ijkl,klab->ijab', tmpbb, taubb)
    tmpaa = tmpbb = tmpabab = None

    dovov = goovv.transpose(0, 2, 1, 3) - goovv.transpose(0, 3, 1, 2)
    dovov = (dovov + dovov.transpose(2, 3, 0, 1)) * .5
    if tri is not None:
        x = tri['dovov'][0]
        dovov += .5 * (x + x.transpose(2, 3, 0, 1))
    put(0, 0, 'ovov', dovov)
    put(0, 0, 'vovo', dovov.transpose(1, 0, 3, 2))
    dOVOV = gOOVV.transpose(0, 2, 1, 3) - gOOVV.transpose(0, 3, 1, 2)
    dOVOV = (dOVOV + dOVOV.transpose(2, 3, 0, 1)) * .5
    if tri is not None:
        x = tri['dovov'][1]
        dOVOV += .5 * (x + x.transpose(2, 3, 0, 1))
    put(1, 1, 'ovov', dOVOV)
    put(1, 1, 'vovo', dOVOV.transpose(1, 0, 3, 2))
    dovOV = goOvV.transpose(0, 2, 1, 3)
    if tri is not None:
        dovOV = dovOV + tri['dovOV']
    put(0, 1, 'ovov', dovOV)
    put(0, 1, 'vovo', dovOV.transpose(1, 0, 3, 2))
    goovv = goOvV = gOOVV = dovov = dOVOV = dovOV = None

    # ---- goooo, goOoO, gOOOO -> doooo, dooOO, dOOOO
    goooo = _ein('ijab,klab->ijkl', l2aa, tauaa) * .125
    goOoO = _ein('ijab,klab->ijkl', l2ab, tauab) * .25
    gOOOO = _ein('ijab,klab->ijkl', l2bb, taubb) * .125
    doooo = goooo.transpose(0, 2, 1, 3) - goooo.transpose(0, 3, 1, 2)
    put(0, 0, 'oooo', doooo + doooo.transpose(1, 0, 3, 2))
    dOOOO = gOOOO.transpose(0, 2, 1, 3) - gOOOO.transpose(0, 3, 1, 2)
    put(1, 1, 'oooo', dOOOO + dOOOO.transpose(1, 0, 3, 2))
    dooOO = goOoO.transpose(0, 2, 1, 3) * 2
    put(0, 1, 'oooo', dooOO + dooOO.transpose(1, 0, 3, 2))
    doooo = dOOOO = dooOO = None

    # ---- gooov, goOoV, gOoOv, gOOOV -> dooov, dooOV, dOOov, dOOOV
    gooov = _ein('jkba,ib->jkia', tauaa, -0.25 * l1a)
    goOoV = _ein('jkba,ib->jkia', tauab, -0.5 * l1a)
    gOoOv = _ein('kjab,ib->jkia', tauab, -0.5 * l1b)
    gOOOV = _ein('jkba,ib->jkia', taubb, -0.25 * l1b)
    gooov += _ein('iljk,la->jkia', goooo, t1a)
    goOoV += _ein('iljk,la->jkia', goOoO, t1b) * 2
    gOoOv += _ein('likj,la->jkia', goOoO, t1a) * 2
    gOOOV += _ein('iljk,la->jkia', gOOOO, t1b)
    goooo = goOoO = gOOOO = None
    tmpa = _ein('icjc->ij', miajb) * .25
    tmpa += _ein('icjc->ij', miAjB) * .25
    tmpb = _ein('icjc->ij', mIAJB) * .25
    tmpb += _ein('icjc->ij', mIaJb) * .25
    gooov -= _ein('ij,ka->jkia', tmpa, t1a)
    goOoV -= _ein('ij,ka->jkia', tmpa, t1b)
    gOoOv -= _ein('ij,ka->jkia', tmpb, t1a)
    gOOOV -= _ein('ij,ka->jkia', tmpb, t1b)
    gooov += _ein('icja,kc->jkia', miajb, .5 * t1a)
    goOoV += _ein('icja,kc->jkia', miAjB, .5 * t1b)
    goOoV -= _ein('icJA,kc->kJiA', miaJB, .5 * t1a)
    gOoOv += _ein('icja,kc->jkia', mIaJb, .5 * t1a)
    gOoOv -= _ein('ICja,KC->KjIa', mIAjb, .5 * t1b)
    gOOOV += _ein('icja,kc->jkia', mIAJB, .5 * t1b)
    gooov += _ein('jkab,ib->jkia', l2aa, .25 * t1a)
    goOoV -= _ein('jkba,ib->jkia', l2ab, .5 * t1a)
    gOoOv -= _ein('kjab,ib->jkia', l2ab, .5 * t1b)
    gOOOV += _ein('jkab,ib->jkia', l2bb, .25 * t1b)
    for s, g in ((0, gooov), (1, gOOOV)):
        d = g.transpose(0, 2, 1, 3) - g.transpose(1, 2, 0, 3)
        if tri is not None:
            d = d + tri['dooov'][s]
        put(s, s, 'ooov', d)
        put(s, s, 'ovoo', d.transpose(2, 3, 0, 1))
        put(s, s, 'oovo', d.transpose(1, 0, 3, 2))
        put(s, s, 'vooo', d.transpose(3, 2, 1, 0))
    dooOV = goOoV.transpose(0, 2, 1, 3)
    dOOov = gOoOv.transpose(0, 2, 1, 3)
    if tri is not None:
        dooOV = dooOV + tri['dooOV']
        dOOov = dOOov + tri['dOOov']
    put(0, 1, 'ooov', dooOV)
    put(0, 1, 'ovoo', dOOov.transpose(2, 3, 0, 1))
    put(0, 1, 'oovo', dooOV.transpose(1, 0, 3, 2))
    put(0, 1, 'vooo', dOOov.transpose(3, 2, 1, 0))
    gooov = goOoV = gOoOv = gOOOV = dooOV = dOOov = d = None

    # ---- govvo, goVvO, gOvVo, gOVVO, goVoV, gOvOv
    govvo = _ein('ia,jb->ibaj', l1a, t1a)
    goVvO = _ein('ia,jb->ibaj', l1a, t1b)
    gOvVo = _ein('ia,jb->ibaj', l1b, t1a)
    gOVVO = _ein('ia,jb->ibaj', l1b, t1b)
    govvo += miajb.transpose(0, 3, 1, 2)
    goVvO += miaJB.transpose(0, 3, 1, 2)
    gOvVo += mIAjb.transpose(0, 3, 1, 2)
    gOVVO += mIAJB.transpose(0, 3, 1, 2)
    goVoV = miAjB.transpose(0, 3, 2, 1)
    gOvOv = mIaJb.transpose(0, 3, 2, 1)
    govvo -= _ein('ikac,jc,kb->ibaj', l2aa, t1a, t1a)
    goVvO -= _ein('iKaC,JC,KB->iBaJ', l2ab, t1b, t1b)
    gOvVo -= _ein('kIcA,jc,kb->IbAj', l2ab, t1a, t1a)
    gOVVO -= _ein('ikac,jc,kb->ibaj', l2bb, t1b, t1b)
    goVoV = goVoV + _ein('iKcA,jc,KB->iBjA', l2ab, t1a, t1b)
    gOvOv = gOvOv + _ein('kIaC,JC,kb->IbJa', l2ab, t1b, t1a)
    for s, g in ((0, govvo), (1, gOVVO)):
        d = g.transpose(0, 2, 1, 3)
        d = (d + d.transpose(3, 2, 1, 0)) * .5
        doovv = -d.transpose(0, 3, 2, 1)
        put(s, s, 'oovv', doovv)
        put(s, s, 'vvoo', doovv.transpose(2, 3, 0, 1))
        put(s, s, 'ovvo', d)
        put(s, s, 'voov', d.transpose(1, 0, 3, 2))
        doovv = None
    dovVO = goVvO.transpose(0, 2, 1, 3)
    dOVvo = gOvVo.transpose(0, 2, 1, 3)
    dooVV = goVoV.transpose(0, 2, 1, 3)
    dOOvv = gOvOv.transpose(0, 2, 1, 3)
    dovVO = (dovVO + dOVvo.transpose(3, 2, 1, 0)) * .5
    dooVV = -(dooVV + dooVV.transpose(1, 0, 3, 2)) * .5
    dOOvv = -(dOOvv + dOOvv.transpose(1, 0, 3, 2)) * .5
    put(0, 1, 'oovv', dooVV)
    put(0, 1, 'vvoo', dOOvv.transpose(2, 3, 0, 1))
    put(0, 1, 'ovvo', dovVO)
    put(0, 1, 'voov', dovVO.transpose(1, 0, 3, 2))
    govvo = goVvO = gOvVo = gOVVO = goVoV = gOvOv = None
    dovVO = dOVvo = dooVV = dOOvv = d = None

    # ---- v^4: gvvvv, gvVvV, gVVVV in slices of their first virtual; only
    # their contraction with c is needed (the vv part of g)
    if nvira:
        h = cp.zeros((nvira, nvira, acc.naux))
        cvv = acc.c[0][nocca:, nocca:]
        for a0, a1 in lib.prange(0, nvira, _vblk(nvira, 3 * nvira ** 3)):
            g = _ein('ijab,ijcd->abcd', tauaa[:, :, a0:a1], l2aa) * .125
            dv = g.transpose(0, 2, 1, 3) - g.transpose(0, 3, 1, 2)
            g = None
            h[a0:a1] = _ein('abcd,cdP->abP', dv, cvv)
            dv = None
        acc.add(0, 'vv', h + h.transpose(1, 0, 2))
    if nvirb:
        h = cp.zeros((nvirb, nvirb, acc.naux))
        cvv = acc.c[1][noccb:, noccb:]
        for a0, a1 in lib.prange(0, nvirb, _vblk(nvirb, 3 * nvirb ** 3)):
            g = _ein('ijab,ijcd->abcd', taubb[:, :, a0:a1], l2bb) * .125
            dv = g.transpose(0, 2, 1, 3) - g.transpose(0, 3, 1, 2)
            g = None
            h[a0:a1] = _ein('abcd,cdP->abP', dv, cvv)
            dv = None
        acc.add(1, 'vv', h + h.transpose(1, 0, 2))
    if nvira and nvirb:
        h1 = cp.zeros((nvira, nvira, acc.naux))
        h2 = cp.zeros((nvirb, nvirb, acc.naux))
        cvv = acc.c[0][nocca:, nocca:]
        cVV = acc.c[1][noccb:, noccb:]
        blk = _vblk(nvira, 3 * nvira * nvirb * nvirb)
        for a0, a1 in lib.prange(0, nvira, blk):
            g = _ein('ijab,ijcd->abcd', tauab[:, :, a0:a1], l2ab) * .25
            dv = g.transpose(0, 2, 1, 3) * 2              # [a, c, B, D]
            g = None
            h1[a0:a1] = _ein('acBD,BDP->acP', dv, cVV)
            h2 += _ein('acBD,acP->BDP', dv, cvv[a0:a1])
            dv = None
        acc.add(0, 'vv', h1 + h1.transpose(1, 0, 2))
        acc.add(1, 'vv', h2 + h2.transpose(1, 0, 2))
    h = h1 = h2 = None

    # ---- o v^3: govvv, goVvV (alpha rows), gOvVv, gOVVV (beta rows), in
    # occupied slices. PySCF's v^4 terms of these blocks, sum_d
    # g_v4[b,c,a,d] t1[i,d], are sum_jk tau[j,k,b,c] (sum_d l2[j,k,a,d]
    # t1[i,d]): o^3 v^3, without the v^4 block.
    tmpa = _ein('kakb->ab', miajb) * .25
    tmpa += _ein('kakb->ab', mIaJb) * .25
    tmpb = _ein('kakb->ab', mIAJB) * .25
    tmpb += _ein('kakb->ab', miAjB) * .25
    xaa = _ein('jkad,id->jkai', l2aa, t1a)
    xab = _ein('jkda,id->jkai', l2ab, t1a)
    xba = _ein('jkad,id->jkai', l2ab, t1b)
    xbb = _ein('jkad,id->jkai', l2bb, t1b)
    if nocca:
        blk = _ovvv_blk(nocca, max(nvira, nvirb) ** 3)
        for i0, i1 in lib.prange(0, nocca, blk):
            sl = slice(i0, i1)
            if nvira:
                g = _ein('ja,ijcb->iacb', .25 * l1a, tauaa[sl])
                g += .125 * _ein('jkbc,jkai->iabc', tauaa, xaa[..., sl])
                g += _ein('ab,ic->iacb', tmpa, t1a[sl])
                g += _ein('kaib,kc->iabc', miajb[:, :, sl], .5 * t1a)
                g += _ein('ijbc,ja->iabc', l2aa[sl], .25 * t1a)
                d = g.transpose(0, 2, 1, 3) - g.transpose(0, 3, 1, 2)
                g = None
                put(0, 0, 'ovvv', d, (i0, i1))
                put(0, 0, 'vvov', d.transpose(2, 3, 0, 1), (i0, i1))
                put(0, 0, 'vvvo', d.transpose(3, 2, 1, 0), (i0, i1))
                put(0, 0, 'vovv', d.transpose(1, 0, 3, 2), (i0, i1))
                d = None
            if nvira and nvirb:
                g = _ein('ja,ijcb->iacb', .5 * l1b, tauab[sl])
                g -= .5 * _ein('jkbc,jkai->iabc', tauab, xab[..., sl])
                g += _ein('ab,ic->iacb', tmpb, t1a[sl])
                g += _ein('KAib,KC->iAbC', mIAjb[:, :, sl], .5 * t1b)
                g -= _ein('kAiB,kc->iAcB', miAjB[:, :, sl], .5 * t1a)
                g += _ein('iJbC,JA->iAbC', l2ab[sl], .5 * t1b)
                d = g.transpose(0, 2, 1, 3)                 # dovVV rows
                g = None
                put(0, 1, 'ovvv', d, (i0, i1))
                put(0, 1, 'vovv', d.transpose(1, 0, 3, 2), (i0, i1))
                d = None
    if noccb:
        blk = _ovvv_blk(noccb, max(nvira, nvirb) ** 3)
        for i0, i1 in lib.prange(0, noccb, blk):
            sl = slice(i0, i1)
            if nvirb:
                g = _ein('ja,ijcb->iacb', .25 * l1b, taubb[sl])
                g += .125 * _ein('jkbc,jkai->iabc', taubb, xbb[..., sl])
                g += _ein('ab,ic->iacb', tmpb, t1b[sl])
                g += _ein('kaib,kc->iabc', mIAJB[:, :, sl], .5 * t1b)
                g += _ein('ijbc,ja->iabc', l2bb[sl], .25 * t1b)
                d = g.transpose(0, 2, 1, 3) - g.transpose(0, 3, 1, 2)
                g = None
                put(1, 1, 'ovvv', d, (i0, i1))
                put(1, 1, 'vvov', d.transpose(2, 3, 0, 1), (i0, i1))
                put(1, 1, 'vvvo', d.transpose(3, 2, 1, 0), (i0, i1))
                put(1, 1, 'vovv', d.transpose(1, 0, 3, 2), (i0, i1))
                d = None
            if nvira and nvirb:
                g = _ein('ja,jibc->iacb', .5 * l1a, tauab[:, sl])
                g -= .5 * _ein('jkcb,jkai->iabc', tauab, xba[..., sl])
                g += _ein('ab,ic->iacb', tmpa, t1b[sl])
                g += _ein('kaIB,kc->IaBc', miaJB[:, :, sl], .5 * t1a)
                g -= _ein('KaIb,KC->IaCb', mIaJb[:, :, sl], .5 * t1b)
                g += _ein('jIcB,ja->IaBc', l2ab[:, sl], .5 * t1a)
                d = g.transpose(0, 2, 1, 3)                 # dOVvv rows
                g = None
                put(0, 1, 'vvov', d.transpose(2, 3, 0, 1), (i0, i1))
                put(0, 1, 'vvvo', d.transpose(3, 2, 1, 0), (i0, i1))
                d = None
    xaa = xab = xba = xbb = None
    if tri is not None:     # the (T) o v^3 increments, contracted with c
        for s in (0, 1):
            h, u = tri['h'][s], tri['u'][s]
            acc.add(s, 'ov', h)
            acc.add(s, 'vo', h.transpose(1, 0, 2))
            acc.add(s, 'vv', u + u.transpose(1, 0, 2))
    g = acc.g
    return [.5 * (x + x.transpose(1, 0, 2)) for x in g]


# -------------------------------------------------------------- gradient
def _lambda(mycc, log, tri=None):
    """Λ of ``mycc``: solved here when ``mycc.l1`` is None or of the other
    kind (CCSD, or CCSD(T) with ``tri``'s sources), from ``mycc.l1`` when
    there is one."""
    kind = 'ccsd' if tri is None else 'ccsd_t'
    if mycc.l1 is None or getattr(mycc, '_lambda_kind', 'ccsd') != kind:
        from electrolites.eom_gpu import _on_pool
        src = None if tri is None else (tri['l1_src'], tri['l2_src'])

        def run():
            return solve_lambda(mycc, mycc.ao2mo(), mycc.t1, mycc.t2,
                                mycc.l1, mycc.l2,
                                max_cycle=mycc.max_cycle,
                                tol=mycc.conv_tol_normt,
                                verbose=mycc.verbose, source=src)
        conv, l1, l2 = _on_pool(run)()
        mycc.converged_lambda = conv
        if not conv:
            log.warn('DF-UCCSD: the Λ equations did not converge')
        mycc.l1 = tuple(cp.asnumpy(x) for x in l1)
        mycc.l2 = tuple(cp.asnumpy(x) for x in l2)
        mycc._lambda_kind = kind
    return mycc.l1, mycc.l2


def grad_elec(mycc, z_tol=1e-8, verbose=None, ccsd_t=False, *, _density=None,
              _density_only=False, _core=None):
    """(relaxed correlation densities [prel_a, prel_b] over all MOs,
    electronic gradient without the nuclear repulsion) of a DF-UCCSD on a
    UHF reference (exact or DF SCF; frozen core). On an ROHF reference the
    densities are the same and the orbital response is ``_grad_rohf``'s.

    Per spin s, with f_s the SCF Fock matrix, gamma_s the response 1-RDM,
    c_s = V^-1 (Q|rs)_s and g_s the three-index 2-RDM (``gamma_P``),

        E_c = sum_s f_s . gamma_s + 1/2 sum_s (pq|P)_s . g^P_s,pq,
        X_s,tp = 2 (f_s gamma_s)_tp + 2 Y_s,tp + [p occ] 2 G_s[gamma]_tp,
        Y_s,tp = sum_qP (tq|P)_s g^P_s,pq,

    G_s[m] the UHF Fock response (J of the total density, K of spin s's
    own). The Z-vector equation couples the spins through G:
    (e_a - e_i) z_s,ai + G_s[z]_ai = X_s,ai - X_s,ia (minus the
    frozen-core term). Every term is spin-resolved ``dfccsd.grad_elec``;
    its closed-shell limit is half the RHF one per spin.

    With ``ccsd_t`` the energy is E_CCSD + E(T) (item 9):
    ``dfuccsd_t_grad.lagrangian`` gives the (T) sources of the Λ
    equations (solved again from the current λ unless it is already the
    CCSD(T) one) and the (T) increments of gamma and g. Its full oo and vv
    blocks carry the off-diagonal Fock dependence of the
    orbital-invariant (T), so the invariance used above still holds;
    ``mycc.e_t`` is set. For EOM, _density(cfit) supplies the complete
    amplitude-relaxed one- and three-index densities for both spins.
    _core adds the occupied orbital constraints of a CVS projector.
    _density_only returns relaxed and fixed-orbital correlation densities
    over all MOs, skipping the nuclear derivative integrals."""
    from gpu4pyscf.lib import logger as glog
    from electrolites.eom_gpu import _on_pool
    mf = mycc._gscf
    mol = mycc.mol
    log = glog.new_logger(mycc, verbose)
    t0 = log.init_timer()
    STATS.clear()
    ts = time.perf_counter()
    rohf = getattr(mycc, 'reference', 'UHF') == 'ROHF'
    if _density is not None and ccsd_t:
        raise ValueError('cannot combine an external response density and (T)')
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('DF-UCCSD gradient: solvent models')
    if not getattr(mf, 'converged', True):
        log.warn('DF-UCCSD gradient: the SCF is not converged; the '
                 'gradient assumes a stationary reference')
    occ = [np.asarray(cp.asnumpy(mycc.mo_occ[s])) for s in (0, 1)]
    nocc = [int(np.count_nonzero(occ[s] > 0)) for s in (0, 1)]
    masks = [np.asarray(m) for m in mycc.get_frozen_mask()]
    if any(np.any(~masks[s][nocc[s]:]) for s in (0, 1)):
        raise NotImplementedError('DF-UCCSD gradient: frozen virtuals')
    act = [np.where(m)[0] for m in masks]
    fro = [np.where(~masks[s][:nocc[s]])[0] for s in (0, 1)]
    tri = None
    if ccsd_t:
        from electrolites import dfuccsd_t_grad
        eris = mycc.ao2mo()
        ints = eris.ints
        Ca0 = mycc._active()
        c0 = []
        for s in (0, 1):
            cf = ints.ri.fit(ints.ri.raw(Ca0[s], Ca0[s]))[1]
            no = ints.nocc[s]
            c0.append((cp.ascontiguousarray(cf[:no, no:]),
                       cp.ascontiguousarray(cf[no:, no:])))
            cf = None
        tri = _on_pool(dfuccsd_t_grad.lagrangian)(eris, mycc.t1, mycc.t2,
                                                  c0, log)
        c0 = eris = None
        mycc.e_t = float(tri['e_t'])
        STATS['triples_detail'] = dict(dfuccsd_t_grad.STATS)
        ts = _stage('triples', ts)
    if _density is None:
        l1, l2 = _lambda(mycc, log, tri)
    if mycc._eris is not None:      # the cached MO blocks are not needed now
        mycc._eris.drop()
    ts = _stage('lambda', ts)

    C = [cp.asarray(mycc.mo_coeff[s]) for s in (0, 1)]
    nmo = C[0].shape[1]
    Ca = [C[s][:, act[s]] for s in (0, 1)]
    Co = [C[s][:, :nocc[s]] for s in (0, 1)]
    Cv = [C[s][:, nocc[s]:] for s in (0, 1)]
    ri = mycc._build_ints().ri

    raw, cfit = [], []
    for s in (0, 1):
        r = ri.raw(Ca[s], Ca[s])
        raw.append(r)
        cfit.append(ri.fit(r)[1])
    r = None
    if _density is not None:
        gam_a, g = _density(cfit)
        _density = None
    else:
        t1 = tuple(cp.asarray(x) for x in mycc.t1)
        t2 = tuple(cp.asarray(x) for x in mycc.t2)
        l1 = tuple(cp.asarray(x) for x in l1)
        l2 = tuple(cp.asarray(x) for x in l2)
        gam_a = gamma1(t1, t2, l1, l2, tri)
        g = _on_pool(gamma_P)(t1, t2, l1, l2, cfit, tri)
        t1 = t2 = l1 = l2 = tri = None
    naux = g[0].shape[-1]
    t0 = log.timer('UCCSD three-index densities', *t0)
    ts = _stage('densities', ts)
    ev = .5 * sum(float(cp.vdot(raw[s], g[s])) for s in (0, 1))
    gt = None
    if not _density_only:
        gt = [cfit[s].reshape(-1, naux).T @ g[s].reshape(-1, naux)
              for s in (0, 1)]
    raw = cfit = None

    Y, gamma = [], []
    for s in (0, 1):
        rawt = ri.raw(C[s], Ca[s])
        y = cp.zeros((nmo, nmo))
        y[:, act[s]] = cp.einsum('tqP,pqP->tp', rawt, g[s])
        Y.append(y)
        gm = cp.zeros((nmo, nmo))
        gm[act[s][:, None], act[s]] = gam_a[s]
        gamma.append(gm)
    rawt = None
    if _density_only:
        g = None
    if rohf:
        return _grad_rohf(mycc, log, ts, z_tol, C, nocc, act, fro, gamma, Y,
                          g, gt, ev, ri, _density_only, _core)
    e = [cp.asarray(mf.mo_energy[s]) for s in (0, 1)]
    if _core is not None:
        from ._cvs_orbitals import relax
        for s in (0, 1):
            relax(gamma[s], 2 * Y[s], e[s], _core[s])
    f = [cp.diag(e[s]) for s in (0, 1)]
    gop, vop = dfmp2_grad._uhf_response(mf, C, Co, Cv)
    Gg = gop(gamma)
    X = []
    for s in (0, 1):
        x = 2 * f[s] @ gamma[s] + 2 * Y[s]
        x[:, :nocc[s]] += 2 * Gg[s][:, :nocc[s]]
        X.append(x)
    Y = Gg = None
    ef = sum(float(cp.vdot(f[s], gamma[s])) for s in (0, 1))
    log.debug('DF-UCCSD: E_c from densities %.12f (f %.12f, V %.12f)',
              ef + ev, ef, ev)
    mycc._grad_ecorr = ef + ev

    # frozen-active occupied rotations, orbitals kept canonical
    Zf, Zfs = [], []
    for s in (0, 1):
        zf = cp.zeros((nmo, nmo))
        if len(fro[s]):
            ao = act[s][act[s] < nocc[s]]
            fs = fro[s]
            zf[fs[:, None], ao] = ((X[s][fs[:, None], ao]
                                    - X[s][ao[:, None], fs].T)
                                   / (e[s][fs][:, None] - e[s][ao][None]))
        Zf.append(zf)
        Zfs.append(.5 * (zf + zf.T))
    L = [X[s][nocc[s]:, :nocc[s]] - X[s][:nocc[s], nocc[s]:].T
         for s in (0, 1)]
    if any(len(x) for x in fro):
        GZf = gop(Zfs)
        for s in (0, 1):
            L[s] = L[s] - 2 * GZf[s][nocc[s]:, :nocc[s]]
        GZf = None
    dia = [e[s][nocc[s]:, None] - e[s][None, :nocc[s]] for s in (0, 1)]
    shapes = [x.shape for x in L]
    n0 = L[0].size

    def pack(xs):
        return cp.concatenate([x.ravel() for x in xs])

    def unpack(x):
        return [x[:n0].reshape(shapes[0]), x[n0:].reshape(shapes[1])]

    def aop(x):
        xs = unpack(x)
        v = vop(xs)
        return pack([dia[s] * xs[s] + v[s] for s in (0, 1)])
    ts = _stage('lagrangian', ts)
    zv, nit = dfmp2_grad._pcg(aop, pack(L), pack([1 / d for d in dia]),
                              tol=z_tol, log=log)
    z = unpack(zv)
    STATS['z_iterations'] = nit
    log.debug('Z-vector converged in %d iterations', nit)
    t0 = log.timer('Z-vector', *t0)
    ts = _stage('z_vector', ts)

    Zs, prel = [], []
    for s in (0, 1):
        zd = cp.zeros((nmo, nmo))
        zd[nocc[s]:, :nocc[s]] = z[s]
        Zs.append(.5 * (zd + zd.T))
        prel.append(gamma[s] - Zs[s] - Zfs[s])
    if _density_only:
        return prel, gamma
    GZ = gop([Zs[s] + Zfs[s] for s in (0, 1)])
    Wao = 0
    for s in (0, 1):
        no = nocc[s]
        eo = e[s][:no]
        W = .25 * (X[s] + X[s].T)
        W[no:, :no] = .5 * (X[s][:no, no:].T - z[s] * eo[None, :])
        W[:no, no:] = W[no:, :no].T
        if len(fro[s]):
            ao = act[s][act[s] < no]
            fs = fro[s]
            wf = .5 * (X[s][ao[:, None], fs].T
                       - Zf[s][fs[:, None], ao] * e[s][ao][None])
            W[fs[:, None], ao] = wf
            W[ao[:, None], fs] = wf.T
        W[:no, :no] -= GZ[s][:no, :no]
        Wao = Wao + C[s] @ W @ C[s].T
    Wao = .5 * (Wao + Wao.T)
    X = GZ = None
    t0 = log.timer('Lagrangian', *t0)

    gs = mf.nuc_grad_method()
    D = cp.asarray(mf.make_rdm1())
    prel_ao = cp.stack([C[s] @ prel[s] @ C[s].T for s in (0, 1)])
    _, hyb = dfmp2_grad._hybrid(mf)
    de = cp.asnumpy(gs.grad_elec())
    de += cp.asnumpy(gs._hcore_energy(prel_ao[0] + prel_ao[1], Wao))
    de += dfmp2_grad._jk_cross_u(mf, gs, D, prel_ao, hyb, prel)
    k3 = dfmp2_grad._AO3c(mol, ri.auxmol)
    for s in (0, 1):
        gamk = k3.to_kernel(cp.ascontiguousarray(.5 * g[s].transpose(2, 0,
                                                                     1)))
        g[s] = None
        gtk = k3.to_kernel(k3.to_kernel(.5 * gt[s]).T).T
        gt[s] = None
        de += k3.grad(Ca[s], Ca[s], gamk, gtk)
        gamk = gtk = None
    log.timer('gradient terms', *t0)
    _stage('derivative_integrals', ts)
    return prel, de


def _grad_rohf(mycc, log, ts, z_tol, C, nocc, act, fro, gamma, Y, g, gt, ev,
               ri, density_only=False, core=None):
    """The ROHF tail of ``grad_elec``: item 7's high-spin ROHF reference
    ([d | s | v] ROHF orbitals, the lowest ``frozen`` of them frozen, the
    active occupied and virtual blocks of each spin semicanonical).

    The Lagrangian is L = E_ROHF + E_c + 2 lambda . c + zeta . F_c, with c
    the ROHF stationarity conditions (item 3, ``dfromp2._rohf_z``) and
    F_c = (F_a + F_b)/2 the Roothaan Fock matrix of the doubly occupied
    block, whose frozen-active elements vanish for the ROHF canonical
    orbitals that define the frozen core.

    - Per spin, in the CC basis, E_c couples to the full spin Fock matrix
      F_s (including its ov block) through gamma_s, and to the integrals
      through g^P_s (Y_s). E_c is invariant to the rotations within each
      spin's active occupied, virtual and frozen blocks (the (T) through
      its full oo and vv blocks, as in item 9).
    - X_s = 2 F_s Q_s + 2 Y_s + [p occ] 2 G_s[Q]_tp; the orbital gradient
      of the spin-summed Lagrangian is sum_s U_s (X_s - X_s^T) U_s^T in the
      ROHF basis (C_s = C_R U_s).
    - Frozen core: Zr_fi = A_fi / (2 (e_f - e_i)) over the frozen f and the
      active doubly occupied i, A the orbital gradient of E_c and e the
      diagonal of F_c; Q_s = gamma_s - U_s^T sym(Zr)/2 U_s (half to each
      spin, as F_c = (F_a + F_b)/2).
    - The [vd, vs, sd] blocks of the spin-summed orbital gradient (beta's
      vo blocks and, with a frozen core, alpha's (s, frozen d) block)
      solve item 3's exact ROHF Z-vector, and
      Q_s += U_s^T Zr_s(lambda) U_s is the relaxed density. With W =
      1/4 sum_s C_s (X_s + X_s^T) C_s^T the gradient is the ROHF gradient
      plus Q . (h, J - K)^x + g^P . (pq|P)^x - W . S^x."""
    from electrolites import dfromp2
    mf = mycc._gscf
    mol = mycc.mol
    t0 = log.init_timer()
    CR, _, nd, ns = dfromp2._ordered(mf)
    nmo = CR.shape[1]
    if nocc != [nd + ns, nd]:
        raise RuntimeError('DF-UCCSD gradient: ROHF occupations')
    FA = [cp.asarray(x) for x in mycc._fao]
    S = cp.asarray(mol.intor_symmetric('int1e_ovlp'))
    U = [CR.T @ S @ C[s] for s in (0, 1)]
    F = [C[s].T @ FA[s] @ C[s] for s in (0, 1)]
    FR = [CR.T @ FA[s] @ CR for s in (0, 1)]
    e = [cp.diag(F[s]) for s in (0, 1)]
    if core is not None:
        from ._cvs_orbitals import relax
        for s in (0, 1):
            relax(gamma[s], 2 * Y[s], e[s], core[s], fock=F[s])
    umf = dfromp2._uhf_like(mf, C, e, nocc)
    Co = [C[s][:, :nocc[s]] for s in (0, 1)]
    Cv = [C[s][:, nocc[s]:] for s in (0, 1)]
    gop, _ = dfmp2_grad._uhf_response(umf, C, Co, Cv)

    def xmat(Q):
        GQ = gop(Q)
        out = []
        for s in (0, 1):
            x = 2 * F[s] @ Q[s] + 2 * Y[s]
            x[:, :nocc[s]] += 2 * GQ[s][:, :nocc[s]]
            out.append(x)
        return out

    ef = sum(float(cp.vdot(F[s], gamma[s])) for s in (0, 1))
    log.debug('DF-UCCSD (ROHF): E_c from densities %.12f (f %.12f, V '
              '%.12f)', ef + ev, ef, ev)
    mycc._grad_ecorr = ef + ev
    # frozen-active doubly occupied rotations: F_c stays diagonal there
    QE = [x.copy() for x in gamma]
    nf = len(fro[0])
    if nf:
        X0 = xmat(gamma)
        if not (np.array_equal(fro[0], np.arange(nf))
                and np.array_equal(fro[1], np.arange(nf))):
            raise NotImplementedError('DF-UCCSD gradient (ROHF): the frozen '
                                      'core must be the lowest ROHF orbitals')
        Fc = .5 * (FR[0] + FR[1])
        off = float(abs(Fc[:nf, nf:nd]).max()) if nd > nf else 0.
        STATS['max |F_c frozen-active|'] = off
        if off > 1e-6:
            log.warn('DF-UCCSD gradient (ROHF): the frozen core is not '
                     'canonical in the Roothaan Fock matrix (max |F_c,fi| '
                     '%.1e)', off)
        A = sum(U[s] @ (X0[s] - X0[s].T) @ U[s].T for s in (0, 1))
        ec = cp.diag(Fc)
        zr = cp.zeros((nmo, nmo))
        zr[:nf, nf:nd] = A[:nf, nf:nd] / (2 * (ec[:nf, None]
                                               - ec[None, nf:nd]))
        zr = .5 * (zr + zr.T)
        for s in (0, 1):
            QE[s] -= U[s].T @ zr @ U[s]
        A = zr = X0 = None
    XE = xmat(QE)
    # the spin-summed orbital gradient in the ROHF basis: with a frozen
    # core of ROHF orbitals, alpha's (s, frozen d) rotations are not
    # redundant and enter the sd block next to beta's vo part
    AE = sum(U[s] @ (XE[s] - XE[s].T) @ U[s].T for s in (0, 1))
    d_, s_, v_ = dfromp2._spatial(nd, ns, nmo)
    rhs = [AE[v_, d_], AE[v_, s_], AE[s_, d_]]
    XE = AE = None
    ts = _stage('lagrangian', ts)
    ZR, nit = dfromp2._rohf_z(umf, CR, FA, nd, ns, None, z_tol, log,
                              'DF-UCCSD', rhs=rhs)
    STATS['z_iterations'] = nit
    STATS['max |ROHF orbital gradient|'] = \
        dfmp2_grad.STATS.get('max |ROHF orbital gradient|')
    t0 = log.timer('Z-vector', *t0)
    ts = _stage('z_vector', ts)
    Q = [QE[s] + U[s].T @ ZR[s] @ U[s] for s in (0, 1)]
    if density_only:
        return Q, gamma
    X = xmat(Q)
    Wao = 0
    Xr = 0
    for s in (0, 1):
        Wao = Wao + C[s] @ X[s] @ C[s].T
        Xr = Xr + U[s] @ X[s] @ U[s].T
    # stationarity: the antisymmetric part of the total X over the
    # non-redundant (vd, vs, sd) and the redundant rotations
    Aa = Xr - Xr.T
    nrm = float(cp.linalg.norm(Xr))
    nonred = float(cp.sqrt(cp.linalg.norm(Aa[v_, d_]) ** 2
                           + cp.linalg.norm(Aa[v_, s_]) ** 2
                           + cp.linalg.norm(Aa[s_, d_]) ** 2))
    STATS['|X - X^T|/|X| non-redundant'] = nonred / nrm
    STATS['|X - X^T|/|X| redundant'] = float(cp.sqrt(max(
        .5 * float(cp.linalg.norm(Aa)) ** 2 - nonred ** 2, 0.))) / nrm
    Aa = Xr = X = None
    Wao = .25 * (Wao + Wao.T)
    t0 = log.timer('Lagrangian', *t0)

    # the ROHF gradient: a UHF-like object in fully semicanonical orbitals
    # (energy-weighted density sum_s D_s F_s D_s, item 3)
    Cf, ef_ = [], []
    for s in (0, 1):
        u = cp.eye(nmo)
        ee = cp.zeros(nmo)
        for b0, b1 in ((0, nocc[s]), (nocc[s], nmo)):
            if b1 > b0:
                ee[b0:b1], u[b0:b1, b0:b1] = cp.linalg.eigh(
                    FR[s][b0:b1, b0:b1])
        Cf.append(CR @ u)
        ef_.append(ee)
    umf_scf = dfromp2._uhf_like(mf, Cf, ef_, nocc)
    gs = umf_scf.nuc_grad_method()
    D = cp.asarray(umf_scf.make_rdm1())
    prel_ao = cp.stack([C[s] @ Q[s] @ C[s].T for s in (0, 1)])
    _, hyb = dfmp2_grad._hybrid(umf)
    de = cp.asnumpy(gs.grad_elec())
    de += cp.asnumpy(gs._hcore_energy(prel_ao[0] + prel_ao[1], Wao))
    de += dfmp2_grad._jk_cross_u(umf, gs, D, prel_ao, hyb, Q)
    k3 = dfmp2_grad._AO3c(mol, ri.auxmol)
    Ca = [C[s][:, act[s]] for s in (0, 1)]
    for s in (0, 1):
        gamk = k3.to_kernel(cp.ascontiguousarray(.5 * g[s].transpose(2, 0,
                                                                     1)))
        g[s] = None
        gtk = k3.to_kernel(k3.to_kernel(.5 * gt[s]).T).T
        gt[s] = None
        de += k3.grad(Ca[s], Ca[s], gamk, gtk)
        gamk = gtk = None
    log.timer('gradient terms', *t0)
    _stage('derivative_integrals', ts)
    return Q, de


class Gradients(lib.StreamObject):
    """DF-UCCSD nuclear gradient (``mycc.Gradients()``) on a UHF or
    semicanonical high-spin ROHF reference; with ``ccsd_t = True``
    (``mycc.Gradients(ccsd_t=True)``) the DF-UCCSD(T) gradient."""

    _keys = {'base', 'mol', 'verbose', 'stdout', 'atmlst', 'de', 'z_tol',
             'prel', 'ccsd_t'}

    def __init__(self, mycc):
        self.base = mycc
        self.mol = mycc.mol
        self.verbose = mycc.verbose
        self.stdout = mycc.stdout
        self.atmlst = None
        self.de = None
        self.z_tol = 1e-8
        self.prel = None
        self.ccsd_t = False

    def kernel(self, atmlst=None):
        mycc = self.base
        if mycc.t1 is None:
            mycc.kernel()
        self.prel, de = grad_elec(mycc, z_tol=self.z_tol,
                                  verbose=self.verbose, ccsd_t=self.ccsd_t)
        from pyscf.grad import rhf as rhf_grad
        de = de + rhf_grad.grad_nuc(mycc.mol)
        if atmlst is not None:
            de = de[atmlst]
        self.de = de
        return de

    grad = kernel

    def as_scanner(self):
        raise NotImplementedError('DF-UCCSD gradient scanner')
