"""Transposes of the real PySCF UCCSD IP/EA actions in packed coordinates.

Each same-spin pair appears twice on unpacking. Seed its two output entries
with half the unpacked left amplitude, except for terms with an explicit
permutation (1-P), which take the full amplitude. At the input, transpose
the unpack by taking the difference of the two entries before packing.
Mixed-spin blocks occur only once. Lower/upper case indices denote alpha/beta.

The array operations are supplied by dfueom on device and by the independent
PySCF reference tests on CPU. No Jacobian or spin-orbital expansion is needed.
"""


def ip(eom, vector, h, einsum):
    """Apply H_IP.T to a packed 1h + 2h1p vector."""
    e = einsum
    (a, b), (aaa, baa, abb, bbb) = eom.vector_to_amplitudes(vector)
    aa, bb = .5 * aaa, .5 * bbb
    taa, tab, tbb = h.t2

    # 1h input
    ga = -e('mi,i->m', h.Foo, a)
    ga -= e('mjbi,ijb->m', h.Woovo, aa)
    ga += e('miBJ,iJB->m', h.WooVO, abb)
    gb = -e('MI,I->M', h.FOO, b)
    gb -= e('MJBI,IJB->M', h.WOOVO, bb)
    gb += e('MIbj,Ijb->M', h.WOOvo, baa)

    # 2h1p -> 1h coupling
    gaa = e('me,i->mie', h.Fov, a) - .5 * e('nime,i->mne', h.Wooov, a)
    gab = e('niME,i->nME', h.WooOV, a) - e('ME,i->iME', h.FOV, a)
    gba = e('NIme,I->Nme', h.WOOov, b) - e('me,I->Ime', h.Fov, b)
    gbb = e('ME,I->MIE', h.FOV, b) - .5 * e('NIME,I->MNE', h.WOOOV, b)

    # Particle and hole lines
    gaa += e('be,ijb->ije', h.Fvv, aa)
    gab += e('BE,iJB->iJE', h.FVV, abb)
    gba += e('be,Ijb->Ije', h.Fvv, baa)
    gbb += e('BE,IJB->IJE', h.FVV, bb)
    gaa -= e('mi,ijb->mjb', h.Foo, aaa)
    gab -= e('mi,iJB->mJB', h.Foo, abb)
    gab -= e('MJ,iJB->iMB', h.FOO, abb)
    gba -= e('MI,Ijb->Mjb', h.FOO, baa)
    gba -= e('mj,Ijb->Imb', h.Foo, baa)
    gbb -= e('MI,IJB->MJB', h.FOO, bbb)

    gaa += .5 * e('minj,ijb->mnb', h.Woooo, aa)
    gab += e('miNJ,iJB->mNB', h.WooOO, abb)
    gba += e('njMI,Ijb->Mnb', h.WooOO, baa)
    gbb += .5 * e('MINJ,IJB->MNB', h.WOOOO, bb)

    gaa += e('mebj,ijb->ime', h.Wovvo, aaa)
    gaa += e('meBJ,iJB->ime', h.WovVO, abb)
    gab += e('MEbj,ijb->iME', h.WOVvo, aaa)
    gab += e('MEBJ,iJB->iME', h.WOVVO, abb)
    gab += e('mEBi,iJB->mJE', h.WoVVo, abb)
    gba += e('meaj,Ija->Ime', h.Wovvo, baa)
    gba += e('MbaI,Ija->Mjb', h.WOvvO, baa)
    gba += e('meBJ,IJB->Ime', h.WovVO, bbb)
    gbb += e('MEaj,Ija->IME', h.WOVvo, baa)
    gbb += e('MEBJ,IJB->IME', h.WOVVO, bbb)

    # Factor the three-operand terms through a virtual vector.
    qe = -e('jibe,ijb->e', taa, aa) - e('iJeB,iJB->e', tab, abb)
    qE = -e('jIbE,Ijb->E', tab, baa) - e('JIBE,IJB->E', tbb, bb)
    gaa += .5 * e('menf,e->mnf', h.Wovov, qe)
    gab += e('meNF,e->mNF', h.WovOV, qe)
    gba += e('nfME,E->Mnf', h.WovOV, qE)
    gbb += .5 * e('MENF,E->MNF', h.WOVOV, qE)
    return eom.amplitudes_to_vector((ga, gb), (
        gaa - gaa.swapaxes(0, 1), gba, gab, gbb - gbb.swapaxes(0, 1)))


def ea(eom, vector, h, einsum, ladder, make_tau):
    """Apply H_EA.T to a packed 1p + 2p1h vector."""
    e = einsum
    (a, b), (aaa, aba, bab, bbb) = eom.vector_to_amplitudes(vector)
    aa, bb = .5 * aaa, .5 * bbb
    ta, tb = h.t1
    taa, tab, tbb = h.t2
    eris = h.eris

    # The bare ladder is symmetric. Transpose the T1 wedge *after* it,
    # before adding any of the other terms to the ladder results.
    gaa, gab, gba, gbb = ladder(eom._cc, (aa, aba, bab, bb), eris)
    ga = 2 * e('jcd,jd->c', gaa, ta) + e('JcD,JD->c', gba, tb)
    gb = 2 * e('JCD,JD->C', gbb, tb) + e('jCd,jd->C', gab, ta)
    ga += e('ac,a->c', h.Fvv, a)
    ga += e('acbj,jab->c', h.Wvvvo, aa)
    ga += e('acBJ,JaB->c', h.WvvVO, bab)
    gb += e('AC,A->C', h.FVV, b)
    gb += e('ACBJ,JAB->C', h.WVVVO, bb)
    gb += e('ACbj,jAb->C', h.WVVvo, aba)

    gaa += e('ld,a->lad', h.Fov, a) + .5 * e('acld,a->lcd', h.Wvvov, a)
    gba += e('LD,a->LaD', h.FOV, a) + e('acLD,a->LcD', h.WvvOV, a)
    gab += e('ld,A->lAd', h.Fov, b) + e('ACld,A->lCd', h.WVVov, b)
    gbb += e('LD,A->LAD', h.FOV, b) + .5 * e('ACLD,A->LCD', h.WVVOV, b)

    # Dressed four-virtual terms, through occupied triples and one
    # three-virtual integral block at a time.
    uaa, uab, ubb = make_tau(h.t2, h.t1, h.t1)
    gaa += .5 * e('menf,mnj->jef', eris.ovov, e('mnab,jab->mnj', uaa, aa))
    gbb += .5 * e('MENF,MNJ->JEF', eris.OVOV, e('MNAB,JAB->MNJ', ubb, bb))
    gba += e('meNF,mNJ->JeF', eris.ovOV, e('mNaB,JaB->mNJ', uab, bab))
    gab += e('nfME,nMj->jEf', eris.ovOV, e('nMbA,jAb->nMj', uab, aba))
    del uaa, uab, ubb

    gaa -= e('mebf,mjb->jef', eris.get_ovvv(slice(None)),
             e('jab,ma->mjb', aaa, ta))
    gbb -= e('MEBF,MJB->JEF', eris.get_OVVV(slice(None)),
             e('JAB,MA->MJB', bbb, tb))
    ovVV = eris.get_ovVV(slice(None))
    gab -= e('meBF,mjB->jFe', ovVV, e('jBa,ma->mjB', aba, ta))
    gba -= e('meBF,mJB->JeF', ovVV, e('JaB,ma->mJB', bab, ta))
    del ovVV
    OVvv = eris.get_OVvv(slice(None))
    gab -= e('MEbf,Mjb->jEf', OVvv, e('jAb,MA->Mjb', aba, tb))
    gba -= e('MEbf,MJb->JfE', OVvv, e('JbA,MA->MJb', bab, tb))
    del OVvv

    gaa += e('ldbj,jab->lad', h.Wovvo, aaa)
    gaa += e('ldBJ,JaB->lad', h.WovVO, bab)
    gba += e('LDbj,jab->LaD', h.WOVvo, aaa)
    gba += e('LDBJ,JaB->LaD', h.WOVVO, bab)
    gba += e('LdaJ,JaB->LdB', h.WOvvO, bab)
    gab += e('ldbj,jAb->lAd', h.Wovvo, aba)
    gab += e('lDAj,jAb->lDb', h.WoVVo, aba)
    gab += e('ldBJ,JAB->lAd', h.WovVO, bbb)
    gbb += e('LDbj,jAb->LAD', h.WOVvo, aba)
    gbb += e('LDBJ,JAB->LAD', h.WOVVO, bbb)

    gaa += e('ac,jab->jcb', h.Fvv, aaa)
    gab += e('AC,jAb->jCb', h.FVV, aba)
    gab += e('bc,jAb->jAc', h.Fvv, aba)
    gba += e('ac,JaB->JcB', h.Fvv, bab)
    gba += e('BC,JaB->JaC', h.FVV, bab)
    gbb += e('AC,JAB->JCB', h.FVV, bbb)
    gaa -= e('lj,jab->lab', h.Foo, aa)
    gab -= e('lj,jAb->lAb', h.Foo, aba)
    gba -= e('LJ,JaB->LaB', h.FOO, bab)
    gbb -= e('LJ,JAB->LAB', h.FOO, bb)

    qk = -e('kjab,jab->k', taa, aa) - e('kJaB,JaB->k', tab, bab)
    qK = -e('jKbA,jAb->K', tab, aba) - e('KJAB,JAB->K', tbb, bb)
    gaa += .5 * e('kcld,k->lcd', h.Wovov, qk)
    gba += e('kcLD,k->LcD', h.WovOV, qk)
    gab += e('ldKC,K->lCd', h.WovOV, qK)
    gbb += .5 * e('KCLD,K->LCD', h.WOVOV, qK)
    return eom.amplitudes_to_vector((ga, gb), (
        gaa - gaa.swapaxes(1, 2), gab, gba, gbb - gbb.swapaxes(1, 2)))
