"""Density-fitted open-shell CCSD and CCSD(T) on the GPU (roadmap M2,
correlation track item 7; plan row E01; `docs/M2_DFUCCSD.md`).

The energy is DF-UCCSD as PySCF's ``pyscf.cc.dfuccsd.UCCSD`` defines it:

- the Fock matrices are the reference SCF's, with exact or density-fitted
  J/K;
- every two-electron MO integral of the CC equations is fitted in one
  auxiliary basis, by default the RI (MP2-fit) basis of the orbital basis:
  (pq|rs) = sum_P B^P_pq B^P_rs, for each spin pair.

References:

- **UHF.** The canonical UHF orbitals.
- **High-spin ROHF.** Spin-unrestricted CC on the ROHF determinant, as
  PySCF's ``UCCSD`` on an ROHF. A frozen core freezes the lowest ROHF
  (spin-restricted) orbitals. The active occupied and the virtual orbitals
  of each spin are then made semicanonical: the oo and vv blocks of that
  spin's Fock matrix become diagonal. The CCSD energy does not change
  under those rotations. The (T) correction is defined in these orbitals
  (the semicanonical ROHF-CCSD(T) of Watts, Gauss and Bartlett, J. Chem.
  Phys. 98, 8718 (1993)), with the f_ov terms of a non-HF reference.

**Amplitude equations.** These are PySCF's ``uccsd.update_amps``, term for
term, on device arrays. Only the integrals are handled differently:

- B for both spins is the only resident integral tensor.
- The o^2 v^2 and smaller blocks are formed once, by GEMMs.
- The o v^3 blocks are rebuilt each iteration in occupied slices.
- The particle-particle ladder sum_ef tau_ijef (ae|bf) is formed in
  virtual blocks: (ae|bf) = B_ae . B_bf, then contracted with tau. For
  the same-spin ladders only i > j and b < a + block are formed: the
  result is antisymmetric in both pairs.

    from electrolites.dfuccsd import DFUCCSD
    mycc = DFUCCSD(mf, frozen=ncore).run()      # mf: GPU4PySCF UHF or ROHF
    e_t = mycc.ccsd_t()
    e_ip, v_ip = mycc.ipccsd(nroots=4)           # see docs/M2_DFUEOM.md
"""
import time

import numpy as np
import cupy as cp

from pyscf import lib
from pyscf.lib import logger
from pyscf.cc import uccsd as pyscf_uccsd

from electrolites import dfmp2_grad

STATS = {}          # seconds per stage of the last run (benchmarks)

_ein = cp.einsum


def _avail():
    # Also used by ADC. Importing fastccsd would patch GPU4PySCF's CCSD.
    return dfmp2_grad._free()


def _tic(name, t):
    cp.cuda.Stream.null.synchronize()
    now = time.perf_counter()
    STATS[name] = STATS.get(name, 0.) + now - t
    return now


# ----------------------------------------------------------- integrals
class _UInts:
    """Fitted MO three-index integrals of one CC or ADC run: B[s][x+y] =
    B^P_pq for spin s (0 alpha, 1 beta) and orbital classes x, y in 'o',
    'v', each (n_x, n_y, naux) and C-contiguous. Restricted ADC passes
    one spatial coefficient matrix. IP without full moments skips vv."""

    def __init__(self, mol, auxmol, C, nocc, *, with_vv=True):
        self.mol, self.auxmol = mol, auxmol
        self.ri = dfmp2_grad._RI(mol, auxmol)
        self.nocc = tuple(nocc)
        self.nmo = tuple(c.shape[1] for c in C)
        self.B = []
        for s, coeff in enumerate(C):
            no = nocc[s]
            o, v = slice(0, no), slice(no, None)
            left = coeff if with_vv else coeff[:, o]
            b = self.ri.fit(self.ri.raw(left, coeff))[0]
            self.B.append({'oo': cp.ascontiguousarray(b[o, o]),
                           'ov': cp.ascontiguousarray(b[o, v])})
            if with_vv:
                self.B[-1]['vv'] = cp.ascontiguousarray(b[v, v])
            b = None
        self.naux = self.B[0]['ov'].shape[-1]

    def _b(self, s, xy):
        if xy == 'vo':
            return self.B[s]['ov'].transpose(1, 0, 2)
        return self.B[s][xy]

    def block(self, name):
        """(pq|rs) by PySCF's eris name: lower case alpha, upper case beta,
        e.g. 'ovOV' = (i a|J B) of shape (o_a, v_a, o_b, v_b)."""
        p, q = name[:2], name[2:]
        sp = 0 if p.islower() else 1
        sq = 0 if q.islower() else 1
        x = self._b(sp, p.lower())
        y = self._b(sq, q.lower())
        out = (x.reshape(-1, self.naux) @ y.reshape(-1, self.naux).T)
        return out.reshape(x.shape[:2] + y.shape[:2])

    def ovvv(self, s1, s2, p0, p1):
        """(m e|a f) for occupied rows p0:p1: m, e of spin s1, a, f of s2."""
        x = self.B[s1]['ov'][p0:p1]
        y = self.B[s2]['vv']
        out = x.reshape(-1, self.naux) @ y.reshape(-1, self.naux).T
        return out.reshape(x.shape[:2] + y.shape[:2])

    def ladder(self, tau, s1, s2):
        """sum_ef tau[i, j, e, f] (a e|b f), a, e of spin s1 and b, f of s2.

        Unrestricted same spin: tau is antisymmetric in (i, j) and in
        (e, f), and so is the result in (i, j) and (a, b). Only i > j
        and, per block of a, b < a1 are formed."""
        no1, no2, nv1, nv2 = tau.shape
        naux = self.naux
        same = len(self.B) == 2 and s1 == s2
        if same:
            ii, jj = np.tril_indices(no1, -1)
            ii, jj = cp.asarray(ii), cp.asarray(jj)
            tx = tau[ii, jj].reshape(-1, nv1 * nv2)
        else:
            tx = tau.reshape(no1 * no2, nv1 * nv2)
        npair = tx.shape[0]
        out = cp.zeros((npair, nv1, nv2))
        if npair == 0 or nv1 == 0 or nv2 == 0:
            return cp.zeros(tau.shape)
        b1 = self.B[s1]['vv']
        b2 = self.B[s2]['vv']
        # (a e|b f) slabs of at most ~1.5 GB (and their transposed copy)
        budget = min(1.5e9, .08 * _avail())
        blk = int(max(1, min(nv1, budget / (8 * nv1 * nv2 * nv2))))
        for a0 in range(0, nv1, blk):
            a1 = min(nv1, a0 + blk)
            nb = a1 if same else nv2
            v = b1[a0:a1].reshape(-1, naux) @ b2[:nb].reshape(-1, naux).T
            v = v.reshape(a1 - a0, nv1, nb, nv2).transpose(0, 2, 1, 3)
            v = cp.ascontiguousarray(v).reshape((a1 - a0) * nb, nv1 * nv2)
            out[:, a0:a1, :nb] = (tx @ v.T).reshape(npair, a1 - a0, nb)
            v = None
        tx = None
        if not same:
            return out.reshape(no1, no2, nv1, nv2)
        upper = cp.triu(cp.ones((nv1, nv1), dtype=bool), 1)     # b > a
        out = cp.where(upper, -out.transpose(0, 2, 1), out)
        full = cp.zeros((no1, no1, nv1, nv1))
        full[ii, jj] = out
        full[jj, ii] = -out
        return full


class _UEris:
    """The fitted MO blocks ``update_amps`` reads, by PySCF's eris names,
    formed on first use and kept (the o^2 v^2 and smaller ones)."""

    def __init__(self, ints, focka, fockb, e_hf):
        self.ints = ints
        self.focka, self.fockb = focka, fockb
        self.mo_energy = (focka.diagonal().copy(), fockb.diagonal().copy())
        self.nocc = ints.nocc
        self.e_hf = e_hf
        self._cache = {}

    def __getattr__(self, name):
        if name.startswith('_') or len(name) != 4 or \
                name.lower().strip('ov') != '':
            raise AttributeError(name)
        c = self.__dict__['_cache']
        if name not in c:
            c[name] = self.__dict__['ints'].block(name)
        return c[name]

    def drop(self):
        self._cache.clear()


# ----------------------------------------------------- amplitude equations
def make_tau_aa(t2aa, t1a, r1a, fac=1.):
    tau = _ein('ia,jb->ijab', t1a, r1a)
    tau -= _ein('ia,jb->jiab', t1a, r1a)
    tau = tau - tau.transpose(0, 1, 3, 2)
    tau *= fac * .5
    tau += t2aa
    return tau


def make_tau_ab(t2ab, t1, r1, fac=1.):
    t1a, t1b = t1
    r1a, r1b = r1
    tau = _ein('ia,jb->ijab', t1a, r1b)
    tau += _ein('ia,jb->ijab', r1a, t1b)
    tau *= fac * .5
    tau += t2ab
    return tau


def make_tau(t2, t1, r1, fac=1.):
    return (make_tau_aa(t2[0], t1[0], r1[0], fac),
            make_tau_ab(t2[1], t1, r1, fac),
            make_tau_aa(t2[2], t1[1], r1[1], fac))


def _oblk(no, nv1, nv2):
    """Occupied rows per o v^3 slice: three such slices of ~2 GB at most."""
    per = 8 * 3 * max(1, nv1 * nv2 * nv2)
    return int(max(1, min(no, min(2e9, .1 * _avail()) / per)))


def update_amps(mycc, t1, t2, eris):
    """PySCF ``uccsd.update_amps`` on the device, with the o v^3 blocks
    from B in occupied slices and the ladders from ``_UInts.ladder``."""
    ints = eris.ints
    t1a, t1b = t1
    t2aa, t2ab, t2bb = t2
    nocca, noccb, nvira, nvirb = t2ab.shape
    mo_ea_o = eris.mo_energy[0][:nocca]
    mo_ea_v = eris.mo_energy[0][nocca:] + mycc.level_shift
    mo_eb_o = eris.mo_energy[1][:noccb]
    mo_eb_v = eris.mo_energy[1][noccb:] + mycc.level_shift
    fova = eris.focka[:nocca, nocca:]
    fovb = eris.fockb[:noccb, noccb:]

    u1a = cp.zeros_like(t1a)
    u1b = cp.zeros_like(t1b)
    t0 = time.perf_counter()
    tauaa, tauab, taubb = make_tau(t2, t1, t1)
    u2aa = ints.ladder(tauaa, 0, 0) * .5
    u2ab = ints.ladder(tauab, 0, 1)
    u2bb = ints.ladder(taubb, 1, 1) * .5
    t0 = _tic('ladder', t0)

    Fooa = .5 * _ein('me,ie->mi', fova, t1a)
    Foob = .5 * _ein('me,ie->mi', fovb, t1b)
    Fvva = -.5 * _ein('me,ma->ae', fova, t1a)
    Fvvb = -.5 * _ein('me,ma->ae', fovb, t1b)
    Fooa += eris.focka[:nocca, :nocca] - cp.diag(mo_ea_o)
    Foob += eris.fockb[:noccb, :noccb] - cp.diag(mo_eb_o)
    Fvva += eris.focka[nocca:, nocca:] - cp.diag(mo_ea_v)
    Fvvb += eris.fockb[noccb:, noccb:] - cp.diag(mo_eb_v)
    wovvo = cp.zeros((nocca, nvira, nvira, nocca))
    wOVVO = cp.zeros((noccb, nvirb, nvirb, noccb))
    woVvO = cp.zeros((nocca, nvirb, nvira, noccb))
    woVVo = cp.zeros((nocca, nvirb, nvirb, nocca))
    wOvVo = cp.zeros((noccb, nvira, nvirb, nocca))
    wOvvO = cp.zeros((noccb, nvira, nvira, noccb))

    if nvira > 0 and nocca > 0:
        for p0, p1 in lib.prange(0, nocca, _oblk(nocca, nvira, nvira)):
            ovvv = ints.ovvv(0, 0, p0, p1)
            ovvv = ovvv - ovvv.transpose(0, 3, 2, 1)
            Fvva += _ein('mf,mfae->ae', t1a[p0:p1], ovvv)
            wovvo[p0:p1] += _ein('jf,mebf->mbej', t1a, ovvv)
            u1a += 0.5 * _ein('mief,meaf->ia', t2aa[p0:p1], ovvv)
            u2aa[:, p0:p1] += _ein('ie,mbea->imab', t1a, ovvv)
            tmp1aa = _ein('ijef,mebf->ijmb', tauaa, ovvv)
            u2aa -= _ein('ijmb,ma->ijab', tmp1aa, t1a[p0:p1] * .5)
            ovvv = tmp1aa = None

    if nvirb > 0 and noccb > 0:
        for p0, p1 in lib.prange(0, noccb, _oblk(noccb, nvirb, nvirb)):
            OVVV = ints.ovvv(1, 1, p0, p1)
            OVVV = OVVV - OVVV.transpose(0, 3, 2, 1)
            Fvvb += _ein('mf,mfae->ae', t1b[p0:p1], OVVV)
            wOVVO[p0:p1] = _ein('jf,mebf->mbej', t1b, OVVV)
            u1b += 0.5 * _ein('MIEF,MEAF->IA', t2bb[p0:p1], OVVV)
            u2bb[:, p0:p1] += _ein('ie,mbea->imab', t1b, OVVV)
            tmp1bb = _ein('ijef,mebf->ijmb', taubb, OVVV)
            u2bb -= _ein('ijmb,ma->ijab', tmp1bb, t1b[p0:p1] * .5)
            OVVV = tmp1bb = None

    if nvirb > 0 and nocca > 0:
        for p0, p1 in lib.prange(0, nocca, _oblk(nocca, nvira, nvirb)):
            ovVV = ints.ovvv(0, 1, p0, p1)
            Fvvb += _ein('mf,mfAE->AE', t1a[p0:p1], ovVV)
            woVvO[p0:p1] = _ein('JF,meBF->mBeJ', t1b, ovVV)
            woVVo[p0:p1] = _ein('jf,mfBE->mBEj', -t1a, ovVV)
            u1b += _ein('mIeF,meAF->IA', t2ab[p0:p1], ovVV)
            u2ab[p0:p1] += _ein('IE,maEB->mIaB', t1b, ovVV)
            tmp1ab = _ein('iJeF,meBF->iJmB', tauab, ovVV)
            u2ab -= _ein('iJmB,ma->iJaB', tmp1ab, t1a[p0:p1])
            ovVV = tmp1ab = None

    if nvira > 0 and noccb > 0:
        for p0, p1 in lib.prange(0, noccb, _oblk(noccb, nvirb, nvira)):
            OVvv = ints.ovvv(1, 0, p0, p1)
            Fvva += _ein('MF,MFae->ae', t1b[p0:p1], OVvv)
            wOvVo[p0:p1] = _ein('jf,MEbf->MbEj', t1a, OVvv)
            wOvvO[p0:p1] = _ein('JF,MFbe->MbeJ', -t1b, OVvv)
            u1a += _ein('iMfE,MEaf->ia', t2ab[:, p0:p1], OVvv)
            u2ab[:, p0:p1] += _ein('ie,MBea->iMaB', t1a, OVvv)
            tmp1abba = _ein('iJeF,MFbe->iJbM', tauab, OVvv)
            u2ab -= _ein('iJbM,MA->iJbA', tmp1abba, t1b[p0:p1])
            OVvv = tmp1abba = None
    t0 = _tic('ovvv', t0)

    eris_ovov = eris.ovov
    eris_ovoo = eris.ovoo
    Woooo = _ein('je,nemi->mnij', t1a, eris_ovoo)
    Woooo = Woooo - Woooo.transpose(0, 1, 3, 2)
    Woooo += eris.oooo.transpose(0, 2, 1, 3)
    Woooo += _ein('ijef,menf->mnij', tauaa, eris_ovov) * .5
    u2aa += _ein('mnab,mnij->ijab', tauaa, Woooo * .5)
    Woooo = tauaa = None
    ovoo = eris_ovoo - eris_ovoo.transpose(2, 1, 0, 3)
    Fooa += _ein('ne,nemi->mi', t1a, ovoo)
    u1a += 0.5 * _ein('mnae,meni->ia', t2aa, ovoo)
    wovvo += _ein('nb,nemj->mbej', t1a, ovoo)
    ovoo = eris_ovoo = None

    tilaa = make_tau_aa(t2[0], t1a, t1a, fac=0.5)
    ovov = eris_ovov - eris_ovov.transpose(0, 3, 2, 1)
    Fvva -= .5 * _ein('mnaf,menf->ae', tilaa, ovov)
    Fooa += .5 * _ein('inef,menf->mi', tilaa, ovov)
    Fova = _ein('nf,menf->me', t1a, ovov)
    u2aa += ovov.transpose(0, 2, 1, 3) * .5
    wovvo -= 0.5 * _ein('jnfb,menf->mbej', t2aa, ovov)
    woVvO += 0.5 * _ein('nJfB,menf->mBeJ', t2ab, ovov)
    tmpaa = _ein('jf,menf->mnej', t1a, ovov)
    wovvo -= _ein('nb,mnej->mbej', t1a, tmpaa)
    eris_ovov = ovov = tmpaa = tilaa = None

    eris_OVOV = eris.OVOV
    eris_OVOO = eris.OVOO
    WOOOO = _ein('je,nemi->mnij', t1b, eris_OVOO)
    WOOOO = WOOOO - WOOOO.transpose(0, 1, 3, 2)
    WOOOO += eris.OOOO.transpose(0, 2, 1, 3)
    WOOOO += _ein('ijef,menf->mnij', taubb, eris_OVOV) * .5
    u2bb += _ein('mnab,mnij->ijab', taubb, WOOOO * .5)
    WOOOO = taubb = None
    OVOO = eris_OVOO - eris_OVOO.transpose(2, 1, 0, 3)
    Foob += _ein('ne,nemi->mi', t1b, OVOO)
    u1b += 0.5 * _ein('mnae,meni->ia', t2bb, OVOO)
    wOVVO += _ein('nb,nemj->mbej', t1b, OVOO)
    OVOO = eris_OVOO = None

    tilbb = make_tau_aa(t2[2], t1b, t1b, fac=0.5)
    OVOV = eris_OVOV - eris_OVOV.transpose(0, 3, 2, 1)
    Fvvb -= .5 * _ein('MNAF,MENF->AE', tilbb, OVOV)
    Foob += .5 * _ein('inef,menf->mi', tilbb, OVOV)
    Fovb = _ein('nf,menf->me', t1b, OVOV)
    u2bb += OVOV.transpose(0, 2, 1, 3) * .5
    wOVVO -= 0.5 * _ein('jnfb,menf->mbej', t2bb, OVOV)
    wOvVo += 0.5 * _ein('jNbF,MENF->MbEj', t2ab, OVOV)
    tmpbb = _ein('jf,menf->mnej', t1b, OVOV)
    wOVVO -= _ein('nb,mnej->mbej', t1b, tmpbb)
    eris_OVOV = OVOV = tmpbb = tilbb = None

    eris_OVoo = eris.OVoo
    eris_ovOO = eris.ovOO
    Fooa += _ein('NE,NEmi->mi', t1b, eris_OVoo)
    u1a -= _ein('nMaE,MEni->ia', t2ab, eris_OVoo)
    wOvVo -= _ein('nb,MEnj->MbEj', t1a, eris_OVoo)
    woVVo += _ein('NB,NEmj->mBEj', t1b, eris_OVoo)
    Foob += _ein('ne,neMI->MI', t1a, eris_ovOO)
    u1b -= _ein('mNeA,meNI->IA', t2ab, eris_ovOO)
    woVvO -= _ein('NB,meNJ->mBeJ', t1b, eris_ovOO)
    wOvvO += _ein('nb,neMJ->MbeJ', t1a, eris_ovOO)
    WoOoO = _ein('JE,NEmi->mNiJ', t1b, eris_OVoo)
    WoOoO += _ein('je,neMI->nMjI', t1a, eris_ovOO)
    WoOoO += eris.ooOO.transpose(0, 2, 1, 3)
    eris_OVoo = eris_ovOO = None

    eris_ovOV = eris.ovOV
    WoOoO += _ein('iJeF,meNF->mNiJ', tauab, eris_ovOV)
    u2ab += _ein('mNaB,mNiJ->iJaB', tauab, WoOoO)
    WoOoO = None

    tilab = make_tau_ab(t2[1], t1, t1, fac=0.5)
    Fvva -= _ein('mNaF,meNF->ae', tilab, eris_ovOV)
    Fvvb -= _ein('nMfA,nfME->AE', tilab, eris_ovOV)
    Fooa += _ein('iNeF,meNF->mi', tilab, eris_ovOV)
    Foob += _ein('nIfE,nfME->MI', tilab, eris_ovOV)
    Fova += _ein('NF,meNF->me', t1b, eris_ovOV)
    Fovb += _ein('nf,nfME->ME', t1a, eris_ovOV)
    u2ab += eris_ovOV.transpose(0, 2, 1, 3)
    wovvo += 0.5 * _ein('jNbF,meNF->mbej', t2ab, eris_ovOV)
    wOVVO += 0.5 * _ein('nJfB,nfME->MBEJ', t2ab, eris_ovOV)
    wOvVo -= 0.5 * _ein('jnfb,nfME->MbEj', t2aa, eris_ovOV)
    woVvO -= 0.5 * _ein('JNFB,meNF->mBeJ', t2bb, eris_ovOV)
    woVVo += 0.5 * _ein('jNfB,mfNE->mBEj', t2ab, eris_ovOV)
    wOvvO += 0.5 * _ein('nJbF,neMF->MbeJ', t2ab, eris_ovOV)
    tmpabab = _ein('JF,meNF->mNeJ', t1b, eris_ovOV)
    tmpbaba = _ein('jf,nfME->MnEj', t1a, eris_ovOV)
    woVvO -= _ein('NB,mNeJ->mBeJ', t1b, tmpabab)
    wOvVo -= _ein('nb,MnEj->MbEj', t1a, tmpbaba)
    woVVo += _ein('NB,NmEj->mBEj', t1b, tmpbaba)
    wOvvO += _ein('nb,nMeJ->MbeJ', t1a, tmpabab)
    tmpabab = tmpbaba = tilab = eris_ovOV = None

    Fova += fova
    Fovb += fovb
    u1a += fova
    u1a += _ein('ie,ae->ia', t1a, Fvva)
    u1a -= _ein('ma,mi->ia', t1a, Fooa)
    u1a -= _ein('imea,me->ia', t2aa, Fova)
    u1a += _ein('iMaE,ME->ia', t2ab, Fovb)
    u1b += fovb
    u1b += _ein('ie,ae->ia', t1b, Fvvb)
    u1b -= _ein('ma,mi->ia', t1b, Foob)
    u1b -= _ein('imea,me->ia', t2bb, Fovb)
    u1b += _ein('mIeA,me->IA', t2ab, Fova)

    eris_oovv = eris.oovv
    eris_ovvo = eris.ovvo
    wovvo -= eris_oovv.transpose(0, 2, 3, 1)
    wovvo += eris_ovvo.transpose(0, 2, 1, 3)
    oovv = eris_oovv - eris_ovvo.transpose(0, 3, 2, 1)
    u1a -= _ein('nf,niaf->ia', t1a, oovv)
    tmp1aa = _ein('ie,mjbe->mbij', t1a, oovv)
    u2aa += 2 * _ein('ma,mbij->ijab', t1a, tmp1aa)
    eris_ovvo = eris_oovv = oovv = tmp1aa = None

    eris_OOVV = eris.OOVV
    eris_OVVO = eris.OVVO
    wOVVO -= eris_OOVV.transpose(0, 2, 3, 1)
    wOVVO += eris_OVVO.transpose(0, 2, 1, 3)
    OOVV = eris_OOVV - eris_OVVO.transpose(0, 3, 2, 1)
    u1b -= _ein('nf,niaf->ia', t1b, OOVV)
    tmp1bb = _ein('ie,mjbe->mbij', t1b, OOVV)
    u2bb += 2 * _ein('ma,mbij->ijab', t1b, tmp1bb)
    eris_OVVO = eris_OOVV = OOVV = tmp1bb = None

    eris_ooVV = eris.ooVV
    eris_ovVO = eris.ovVO
    woVVo -= eris_ooVV.transpose(0, 2, 3, 1)
    woVvO += eris_ovVO.transpose(0, 2, 1, 3)
    u1b += _ein('nf,nfAI->IA', t1a, eris_ovVO)
    tmp1ab = _ein('ie,meBJ->mBiJ', t1a, eris_ovVO)
    tmp1ab += _ein('IE,mjBE->mBjI', t1b, eris_ooVV)
    u2ab -= _ein('ma,mBiJ->iJaB', t1a, tmp1ab)
    eris_ooVV = eris_ovVO = tmp1ab = None

    eris_OOvv = eris.OOvv
    eris_OVvo = eris.OVvo
    wOvvO -= eris_OOvv.transpose(0, 2, 3, 1)
    wOvVo += eris_OVvo.transpose(0, 2, 1, 3)
    u1a += _ein('NF,NFai->ia', t1b, eris_OVvo)
    tmp1ba = _ein('IE,MEbj->MbIj', t1b, eris_OVvo)
    tmp1ba += _ein('ie,MJbe->MbJi', t1a, eris_OOvv)
    u2ab -= _ein('MA,MbIj->jIbA', t1b, tmp1ba)
    eris_OOvv = eris_OVvo = tmp1ba = None

    u2aa += 2 * _ein('imae,mbej->ijab', t2aa, wovvo)
    u2aa += 2 * _ein('iMaE,MbEj->ijab', t2ab, wOvVo)
    u2bb += 2 * _ein('imae,mbej->ijab', t2bb, wOVVO)
    u2bb += 2 * _ein('mIeA,mBeJ->IJAB', t2ab, woVvO)
    u2ab += _ein('imae,mBeJ->iJaB', t2aa, woVvO)
    u2ab += _ein('iMaE,MBEJ->iJaB', t2ab, wOVVO)
    u2ab += _ein('iMeA,MbeJ->iJbA', t2ab, wOvvO)
    u2ab += _ein('IMAE,MbEj->jIbA', t2bb, wOvVo)
    u2ab += _ein('mIeA,mbej->jIbA', t2ab, wovvo)
    u2ab += _ein('mIaE,mBEj->jIaB', t2ab, woVVo)
    wovvo = wOVVO = woVvO = wOvVo = woVVo = wOvvO = None

    Ftmpa = Fvva - .5 * _ein('mb,me->be', t1a, Fova)
    Ftmpb = Fvvb - .5 * _ein('mb,me->be', t1b, Fovb)
    u2aa += _ein('ijae,be->ijab', t2aa, Ftmpa)
    u2bb += _ein('ijae,be->ijab', t2bb, Ftmpb)
    u2ab += _ein('iJaE,BE->iJaB', t2ab, Ftmpb)
    u2ab += _ein('iJeA,be->iJbA', t2ab, Ftmpa)
    Ftmpa = Fooa + 0.5 * _ein('je,me->mj', t1a, Fova)
    Ftmpb = Foob + 0.5 * _ein('je,me->mj', t1b, Fovb)
    u2aa -= _ein('imab,mj->ijab', t2aa, Ftmpa)
    u2bb -= _ein('imab,mj->ijab', t2bb, Ftmpb)
    u2ab -= _ein('iMaB,MJ->iJaB', t2ab, Ftmpb)
    u2ab -= _ein('mIaB,mj->jIaB', t2ab, Ftmpa)

    eris_ovoo = eris.ovoo
    eris_OVOO = eris.OVOO
    eris_OVoo = eris.OVoo
    eris_ovOO = eris.ovOO
    ovoo = eris_ovoo - eris_ovoo.transpose(2, 1, 0, 3)
    OVOO = eris_OVOO - eris_OVOO.transpose(2, 1, 0, 3)
    u2aa -= _ein('ma,jbim->ijab', t1a, ovoo)
    u2bb -= _ein('ma,jbim->ijab', t1b, OVOO)
    u2ab -= _ein('ma,JBim->iJaB', t1a, eris_OVoo)
    u2ab -= _ein('MA,ibJM->iJbA', t1b, eris_ovOO)
    eris_ovoo = eris_OVoo = eris_OVOO = eris_ovOO = ovoo = OVOO = None

    u2aa *= .5
    u2bb *= .5
    u2aa = u2aa - u2aa.transpose(0, 1, 3, 2)
    u2aa = u2aa - u2aa.transpose(1, 0, 2, 3)
    u2bb = u2bb - u2bb.transpose(0, 1, 3, 2)
    u2bb = u2bb - u2bb.transpose(1, 0, 2, 3)

    eia_a = mo_ea_o[:, None] - mo_ea_v
    eia_b = mo_eb_o[:, None] - mo_eb_v
    u1a /= eia_a
    u1b /= eia_b
    u2aa /= eia_a[:, None, :, None] + eia_a[None, :, None, :]
    u2ab /= eia_a[:, None, :, None] + eia_b[None, :, None, :]
    u2bb /= eia_b[:, None, :, None] + eia_b[None, :, None, :]
    _tic('o2v2', t0)
    return (u1a, u1b), (u2aa, u2ab, u2bb)


def energy(t1, t2, eris):
    """PySCF ``uccsd.energy``."""
    t1a, t1b = t1
    t2aa, t2ab, t2bb = t2
    nocca, noccb = t2ab.shape[:2]
    ovov, OVOV, ovOV = eris.ovov, eris.OVOV, eris.ovOV
    fova = eris.focka[:nocca, nocca:]
    fovb = eris.fockb[:noccb, noccb:]
    e = cp.vdot(fova, t1a) + cp.vdot(fovb, t1b)
    taa = t2aa + _ein('ia,jb->ijab', t1a, t1a) * 2
    tbb = t2bb + _ein('ia,jb->ijab', t1b, t1b) * 2
    tab = t2ab + _ein('ia,jb->ijab', t1a, t1b)
    e += .25 * _ein('ijab,iajb', taa, ovov)
    e -= .25 * _ein('ijab,ibja', taa, ovov)
    e += .25 * _ein('ijab,iajb', tbb, OVOV)
    e -= .25 * _ein('ijab,ibja', tbb, OVOV)
    e += _ein('iJaB,iaJB', tab, ovOV)
    return float(e)


def init_amps(eris):
    """MP2 amplitudes and energy (PySCF ``UCCSD.init_amps``)."""
    nocca, noccb = eris.nocc
    ea, eb = eris.mo_energy
    eia_a = ea[:nocca, None] - ea[nocca:]
    eia_b = eb[:noccb, None] - eb[noccb:]
    t1a = eris.focka[:nocca, nocca:] / eia_a
    t1b = eris.fockb[:noccb, noccb:] / eia_b
    t2aa = eris.ovov.transpose(0, 2, 1, 3) / (eia_a[:, None, :, None]
                                             + eia_a[None, :, None, :])
    t2ab = eris.ovOV.transpose(0, 2, 1, 3) / (eia_a[:, None, :, None]
                                             + eia_b[None, :, None, :])
    t2bb = eris.OVOV.transpose(0, 2, 1, 3) / (eia_b[:, None, :, None]
                                             + eia_b[None, :, None, :])
    t2aa = t2aa - t2aa.transpose(0, 1, 3, 2)
    t2bb = t2bb - t2bb.transpose(0, 1, 3, 2)
    e = _ein('iJaB,iaJB', t2ab, eris.ovOV)
    e += .25 * _ein('ijab,iajb', t2aa, eris.ovov)
    e -= .25 * _ein('ijab,ibja', t2aa, eris.ovov)
    e += .25 * _ein('ijab,iajb', t2bb, eris.OVOV)
    e -= .25 * _ein('ijab,ibja', t2bb, eris.OVOV)
    return float(e), (t1a, t1b), (t2aa, t2ab, t2bb)


# --------------------------------------------------------- DIIS packing
class _Pack:
    """(t1a, t1b, t2aa, t2ab, t2bb) <-> one vector with the same-spin
    doubles packed over i > j, a > b (PySCF's ``amplitudes_to_vector``
    elements, so norm(t_new - t) is PySCF's)."""

    def __init__(self, nocca, noccb, nvira, nvirb):
        self.dims = nocca, noccb, nvira, nvirb
        self.oa = [cp.asarray(x) for x in np.tril_indices(nocca, -1)]
        self.ob = [cp.asarray(x) for x in np.tril_indices(noccb, -1)]
        self.va = [cp.asarray(x) for x in np.tril_indices(nvira, -1)]
        self.vb = [cp.asarray(x) for x in np.tril_indices(nvirb, -1)]

    @staticmethod
    def _s4(t2, o, v):
        return t2[o[0], o[1]][:, v[0], v[1]].ravel()

    def pack(self, t1, t2):
        return cp.concatenate([t1[0].ravel(), t1[1].ravel(),
                               self._s4(t2[0], self.oa, self.va),
                               self._s4(t2[2], self.ob, self.vb),
                               t2[1].ravel()])

    @staticmethod
    def _unpack_s4(x, no, nv, o, v):
        t2 = cp.zeros((no, no, nv, nv))
        x = x.reshape(len(o[0]), len(v[0]))
        tmp = cp.zeros((len(o[0]), nv, nv))
        tmp[:, v[0], v[1]] = x
        tmp[:, v[1], v[0]] = -x
        t2[o[0], o[1]] = tmp
        t2[o[1], o[0]] = -tmp
        return t2

    def unpack(self, vec):
        oa, ob, va, vb = self.dims
        sizes = [oa * va, ob * vb, len(self.oa[0]) * len(self.va[0]),
                 len(self.ob[0]) * len(self.vb[0]), oa * ob * va * vb]
        parts = cp.split(vec, np.cumsum(sizes)[:-1].tolist())
        t1 = (parts[0].reshape(oa, va).copy(), parts[1].reshape(ob, vb).copy())
        t2 = (self._unpack_s4(parts[2], oa, va, self.oa, self.va),
              parts[4].reshape(oa, ob, va, vb).copy(),
              self._unpack_s4(parts[3], ob, vb, self.ob, self.vb))
        return t1, t2


def kernel(mycc, eris, t1=None, t2=None, max_cycle=50, tol=1e-8,
           tolnormt=1e-6, verbose=None):
    """PySCF's CCSD driver (``ccsd.kernel``) on the device: DIIS on every
    iteration, converged when |dE| < tol and norm(t_new - t) <
    tolnormt. Returns (converged, e_corr, t1, t2) with device arrays."""
    from gpu4pyscf.lib.diis import DIIS
    log = logger.new_logger(mycc, verbose)
    if t1 is None or t2 is None:
        emp2, t1, t2 = init_amps(eris)
        mycc.emp2 = emp2
        log.info('Init t2, MP2 energy = %.15g', emp2)
    else:
        t1 = tuple(cp.asarray(x) for x in t1)
        t2 = tuple(cp.asarray(x) for x in t2)
    nocca, noccb, nvira, nvirb = t2[1].shape
    pk = _Pack(nocca, noccb, nvira, nvirb)
    eold = 0
    eccsd = energy(t1, t2, eris)
    log.info('Init E_corr(UCCSD) = %.15g', eccsd)
    space = getattr(mycc, 'diis_space', 6)
    nvec = pk.pack(t1, t2).size
    adiis = DIIS(incore=2 * space * 8 * nvec < .2 * _avail())
    adiis.space = space
    conv = False
    for it in range(max_cycle):
        t0 = time.perf_counter()
        t1new, t2new = update_amps(mycc, t1, t2, eris)
        vnew = pk.pack(t1new, t2new)
        normt = float(cp.linalg.norm(vnew - pk.pack(t1, t2)))
        t1 = t2 = t1new = t2new = None
        if mycc.diis and it >= mycc.diis_start_cycle:
            vnew = adiis.update(vnew)
        t1, t2 = pk.unpack(vnew)
        vnew = None
        eold, eccsd = eccsd, energy(t1, t2, eris)
        cp.cuda.Stream.null.synchronize()
        log.info('cycle = %d  E_corr(UCCSD) = %.15g  dE = %.9g  '
                 'norm(t1,t2) = %.6g  (%.2f s)', it + 1, eccsd,
                 eccsd - eold, normt, time.perf_counter() - t0)
        if abs(eccsd - eold) < tol and normt < tolnormt:
            conv = True
            break
    STATS['cycles'] = it + 1
    return conv, eccsd, t1, t2


# ------------------------------------------------------------- the class
def _auxmol(mol, auxbasis):
    from pyscf import df
    if auxbasis is None:
        auxbasis = df.make_auxbasis(mol, mp2fit=True)
    return df.make_auxmol(mol, auxbasis)


def _reference(mf, frozen):
    """(host UHF object, full MO pairs, occupation pairs, AO Fock pair,
    E_HF) of a GPU UHF or high-spin ROHF.

    ROHF: the orbitals [doubly | singly | virtual], frozen-core rows kept,
    and per spin the active occupied and the virtual blocks made
    semicanonical in that spin's Fock matrix."""
    from pyscf import scf as pscf
    if mf.istype('UHF'):
        dm = mf.make_rdm1()
        fao = mf.get_fock(dm=dm)
        e_hf = float(mf.energy_tot(dm=dm))
        C = (cp.asarray(mf.mo_coeff[0]), cp.asarray(mf.mo_coeff[1]))
        occ = (cp.asnumpy(mf.mo_occ[0]), cp.asnumpy(mf.mo_occ[1]))
        return (mf.to_cpu(), C, occ, (cp.asarray(fao[0]), cp.asarray(fao[1])),
                e_hf)
    from electrolites.dfromp2 import _ordered
    CR, idx, nd, ns = _ordered(mf)
    nmo = CR.shape[1]
    dm = mf.make_rdm1()
    f = mf.get_fock(dm=dm)
    fao = (cp.asarray(f.focka), cp.asarray(f.fockb))
    e_hf = float(mf.energy_tot(dm=dm))
    if frozen is None:
        ncore = 0
    elif isinstance(frozen, (int, np.integer)):
        ncore = int(frozen)
    else:
        raise NotImplementedError('DFUCCSD on an ROHF: frozen must be the '
                                  'number of core orbitals')
    if ncore > nd:
        raise ValueError('frozen core larger than the doubly occupied space')
    nocc = (nd + ns, nd)
    C, occ = [], []
    for s in (0, 1):
        fm = CR.T @ fao[s] @ CR
        u = cp.eye(nmo)
        for b0, b1 in ((ncore, nocc[s]), (nocc[s], nmo)):
            if b1 > b0:
                _, u[b0:b1, b0:b1] = cp.linalg.eigh(fm[b0:b1, b0:b1])
        C.append(CR @ u)
        o = np.zeros(nmo)
        o[:nocc[s]] = 1
        occ.append(o)
    umf = pscf.addons.convert_to_uhf(mf.to_cpu())
    return umf, tuple(C), tuple(occ), fao, e_hf


class DFUCCSD(pyscf_uccsd.UCCSD):
    """Open-shell DF-CCSD and CCSD(T) on a GPU4PySCF UHF or high-spin ROHF
    (exact or DF SCF).

    ``auxbasis`` fits the CC integrals (default: the orbital basis's RI
    basis, PySCF's ``make_auxbasis(mol, mp2fit=True)``, as
    ``pyscf.cc.dfuccsd``). ``frozen``: as PySCF's UCCSD for a UHF; the
    number of frozen core orbitals for an ROHF. ``t1``, ``t2`` are host
    arrays after ``kernel``."""

    _keys = {'auxbasis', 'auxmol', '_gscf', '_ints', '_eris', '_fao',
             'e_t', 'reference', '_lambda_kind'}

    def __init__(self, mf, frozen=None, auxbasis=None):
        if mf.istype('KohnShamDFT'):
            raise NotImplementedError('DFUCCSD: HF references only')
        if not (mf.istype('UHF') or mf.istype('ROHF')):
            raise NotImplementedError('DFUCCSD: UHF or ROHF references '
                                      '(DFCCSD for RHF)')
        if getattr(mf, 'device', 'cpu') != 'gpu':
            mf = mf.to_gpu()
        self.reference = 'ROHF' if mf.istype('ROHF') else 'UHF'
        umf, C, occ, fao, e_hf = _reference(mf, frozen)
        pyscf_uccsd.UCCSD.__init__(
            self, umf, frozen=frozen,
            mo_coeff=(cp.asnumpy(C[0]), cp.asnumpy(C[1])), mo_occ=occ)
        self._gscf = mf
        self._fao = fao
        self._e_hf = e_hf
        self.auxbasis = auxbasis
        self.auxmol = _auxmol(mf.mol, auxbasis)
        self._ints = None
        self._eris = None
        self.e_t = None

    def get_e_hf(self, mo_coeff=None):
        return self._e_hf

    def _active(self):
        masks = self.get_frozen_mask()
        C = (cp.asarray(self.mo_coeff[0])[:, cp.asarray(masks[0])],
             cp.asarray(self.mo_coeff[1])[:, cp.asarray(masks[1])])
        return C

    def _build_ints(self):
        if self._ints is None:
            C = self._active()
            self._ints = _UInts(self.mol, self.auxmol, C, self.nocc)
        return self._ints

    def ao2mo(self, mo_coeff=None):
        """Device eris (``_UEris``) of the active space."""
        if self._eris is None:
            ints = self._build_ints()
            Ca, Cb = self._active()
            fa = Ca.T @ self._fao[0] @ Ca
            fb = Cb.T @ self._fao[1] @ Cb
            self._eris = _UEris(ints, fa, fb, self._e_hf)
        return self._eris

    def reset(self, mol=None):
        self._ints = self._eris = None
        return super().reset(mol)

    def ccsd(self, t1=None, t2=None, eris=None, mbpt2=False):
        from electrolites.eom_gpu import _on_pool
        if mbpt2:
            raise NotImplementedError
        if self.verbose >= logger.WARN:
            self.check_sanity()
        self.dump_flags()
        STATS.clear()
        t0 = time.perf_counter()
        self.e_hf = self.get_e_hf()

        def run():
            eris = self.ao2mo()
            return kernel(self, eris, t1, t2, max_cycle=self.max_cycle,
                          tol=self.conv_tol, tolnormt=self.conv_tol_normt,
                          verbose=self.verbose)
        conv, e, t1d, t2d = _on_pool(run)()
        STATS['ccsd_s'] = time.perf_counter() - t0
        self.converged, self.e_corr = conv, e
        self.t1 = tuple(cp.asnumpy(x) for x in t1d)
        self.t2 = tuple(cp.asnumpy(x) for x in t2d)
        # Lambda (including a triples-corrected Lambda) belongs to the
        # previous amplitudes. Do not reuse it for a new state or geometry.
        self.l1 = self.l2 = self._lambda_kind = None
        self.converged_lambda = False
        self._finalize()
        return self.e_corr, self.t1, self.t2

    def kernel(self, t1=None, t2=None, eris=None, mbpt2=False):
        return self.ccsd(t1, t2, eris, mbpt2)

    def ccsd_t(self, t1=None, t2=None, eris=None):
        """The (T) correction on the device (``uccsd_t_gpu``)."""
        from electrolites import uccsd_t_gpu
        from electrolites.eom_gpu import _on_pool
        if t1 is None:
            t1 = self.t1
        if t2 is None:
            t2 = self.t2
        self.e_t = _on_pool(uccsd_t_gpu.kernel)(self, self.ao2mo(), t1, t2,
                                               verbose=self.verbose)
        return self.e_t

    uccsd_t = ccsd_t

    def solve_lambda(self, t1=None, t2=None, l1=None, l2=None, eris=None):
        """The UCCSD Λ equations on the device (``dfuccsd_grad``); sets
        and returns host ``l1``, ``l2``."""
        from electrolites import dfuccsd_grad
        from electrolites.eom_gpu import _on_pool
        if t1 is None:
            t1 = self.t1
        if t2 is None:
            t2 = self.t2

        def run():
            return dfuccsd_grad.solve_lambda(
                self, self.ao2mo(), t1, t2, l1, l2,
                max_cycle=self.max_cycle, tol=self.conv_tol_normt,
                verbose=self.verbose)
        conv, l1d, l2d = _on_pool(run)()
        self.converged_lambda = conv
        self.l1 = tuple(cp.asnumpy(x) for x in l1d)
        self.l2 = tuple(cp.asnumpy(x) for x in l2d)
        self._lambda_kind = 'ccsd'
        return self.l1, self.l2

    # EOM-CCSD on the device (``dfueom``, item 11): PySCF's UHF EOM
    # equations, fitted integrals and ladders, device Davidson
    def EOMIP(self):
        from electrolites import dfueom
        return dfueom.EOMIP(self)

    def EOMEA(self):
        from electrolites import dfueom
        return dfueom.EOMEA(self)

    def EOMEESpinKeep(self):
        from electrolites import dfueom
        return dfueom.EOMEESpinKeep(self)

    def EOMEESpinFlip(self):
        from electrolites import dfueom
        return dfueom.EOMEESpinFlip(self)

    def EOMEE(self):
        from electrolites import dfueom
        return dfueom.EOMEE(self)

    eomip_method, eomea_method, eomee_method = EOMIP, EOMEA, EOMEE

    def ipccsd(self, nroots=1, left=False, koopmans=False, guess=None,
               partition=None, eris=None):
        return self.EOMIP().kernel(nroots, left, koopmans, guess, partition, eris)

    def eaccsd(self, nroots=1, left=False, koopmans=False, guess=None,
               partition=None, eris=None):
        return self.EOMEA().kernel(nroots, left, koopmans, guess, partition, eris)

    def dyson_orbitals(self, sector='IP', nroots=1, koopmans=False, guess=None,
                       *, core=None, spin=None):
        """Two-sided ground-state IP/EA Dyson orbitals and pole strengths.

        Runs CCSD Lambda if needed. Returns a ``ueom_dyson.DysonOrbitals``
        with one row per root, even for a single root. For CVS-IP, select
        full occupied MO indices with ``core`` and optionally restrict the
        removed spin. See ``electrolites.cvs.space``.
        """
        from electrolites.ueom_dyson import dyson_orbitals
        return dyson_orbitals(self, sector, nroots, koopmans, guess, core=core, spin=spin)

    def eomee_ccsd(self, nroots=1, koopmans=False, guess=None, eris=None, *, left=False):
        return self.EOMEESpinKeep().kernel(nroots, koopmans, guess, eris, left=left)

    def eomee_properties(self, nroots=1, *, core=None, koopmans=False, guess=None,
                         conv_tol=1e-11, with_density=False):
        """Paired EE roots, length-gauge transition dipoles and oscillator strengths.

        Optional CVS holes use full MO columns. With with_density=True,
        dm_0k and dm_k0 hold alpha and beta active-MO matrices per root.
        See docs/M3_UEOM_PROPERTIES.md for the normalization and indexing.
        """
        from electrolites.ueom_properties import kernel
        return kernel(self, nroots, core=core, koopmans=koopmans, guess=guess,
                      conv_tol=conv_tol, with_density=with_density)

    def eomee_grad(self, index=None, *, core=None, **kwargs):
        """Analytic spin-conserving EE state gradient. Use core for cvs_grad.kernel."""
        if core is not None:
            from . import cvs_grad
            return cvs_grad.kernel(self, core, 'EE', index, **kwargs)
        from electrolites import eom_grad
        return eom_grad.kernel(self, index, **kwargs)

    def ipccsd_grad(self, index=None, *, core=None, **kwargs):
        """Analytic ionized-state gradient. Use core for cvs_grad.kernel."""
        if core is not None:
            from . import cvs_grad
            return cvs_grad.kernel(self, core, 'IP', index, **kwargs)
        from electrolites import eom_charged_grad
        return eom_charged_grad.kernel(self, 'IP', index, **kwargs)

    def eaccsd_grad(self, index=None, **kwargs):
        """Analytic electron-attached gradient. See eom_charged_grad.kernel."""
        from electrolites import eom_charged_grad
        return eom_charged_grad.kernel(self, 'EA', index, **kwargs)

    def eomsf_ccsd(self, nroots=1, koopmans=False, guess=None, eris=None, *, left=False):
        """Real spin-flip EOM-CCSD roots in the combined M_s +/- 1 space.

        Set left=True for independently normalized packed left eigenvectors.
        To target the same states, pass the right vectors as guess rows.
        """
        return self.EOMEESpinFlip().kernel(nroots, koopmans, guess, eris, left=left)

    def eomsf_pairs(self, nroots=1, *, delta_ms=None, conv_tol=1e-12,
                    degeneracy_tol=1e-7):
        """Biorthogonal low spin-flip roots, with both residuals in Eh.

        delta_ms=-1 selects alpha to beta, +1 selects beta to alpha.
        None merges both spectra. Complete a group crossing nroots within
        degeneracy_tol (Eh). See docs/M3_UEOM_SF_LEFT.md for conventions.
        """
        from electrolites import _ueom_sf_left
        from electrolites.eom_gpu import _on_pool
        return _on_pool(_ueom_sf_left.pairs)(self, nroots, delta_ms,
                                              conv_tol, degeneracy_tol)

    def eeccsd(self, nroots=1, koopmans=False, guess=None, eris=None):
        return self.EOMEE().kernel(nroots, koopmans, guess, eris)

    def nuc_grad_method(self, ccsd_t=False):
        """The DF-UCCSD gradient, or with ``ccsd_t=True`` the DF-UCCSD(T)
        gradient (``dfuccsd_t_grad``)."""
        from electrolites import dfuccsd_grad
        g = dfuccsd_grad.Gradients(self)
        g.ccsd_t = ccsd_t
        return g

    Gradients = nuc_grad_method
