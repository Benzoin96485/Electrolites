"""Density-fitted closed-shell CCSD on the GPU, with Λ, densities and
analytic nuclear gradients (roadmap M2, correlation track item 5;
`docs/M2_DFCCSD_GRAD.md`).

The energy is DF-CCSD as PySCF's ``pyscf.cc.dfccsd.RCCSD`` defines it:

- the Fock matrix is the reference SCF's, with exact or density-fitted
  J/K;
- every two-electron MO integral of the CC equations is fitted in one
  auxiliary basis, by default the RI (MP2-fit) basis of the orbital basis:
  (pq|rs) = sum_P B^P_pq B^P_rs.

The amplitude, Λ and EOM equations are the GPU closed-shell CCSD's
(``fastccsd``, ``ccsd_lambda_gpu``, ``eom_gpu``), unchanged. Only their
integrals differ:

- the MO blocks come from B;
- the AO-direct ladder blocks are filled from B in the integral loop's own
  AO basis.

    from electrolites.dfccsd import DFCCSD
    mycc = DFCCSD(mf, frozen=ncore).run()
    g = mycc.Gradients().kernel()

**Why density fitting.** A conventional CCSD gradient contracts the
non-separable 2-RDM with four-centre derivative integrals: an nao^4 AO
2-PDM, which PySCF keeps on disk. DF reduces every non-separable term to
three-index derivatives, which GPU4PySCF's DF gradient kernel already
evaluates (``dfmp2_grad._AO3c``).
"""
import numpy as np
import cupy as cp

from pyscf import lib
from pyscf.lib import logger

from electrolites import dfmp2_grad

STATS = {}          # seconds per stage of the last gradient (benchmarks)


def _stage(name, t):
    import time
    cp.cuda.Stream.null.synchronize()
    now = time.perf_counter()
    STATS[name] = STATS.get(name, 0.) + now - t
    return now


class _DFInts:
    """Fitted MO integrals of one CC run: B^P_pq over the active MOs, and
    the AO-basis B on demand for the AO-direct ladder blocks."""

    def __init__(self, mycc, auxmol):
        mask = cp.asarray(mycc.get_frozen_mask())
        self.C = cp.asarray(mycc.mo_coeff)[:, mask]
        self.nact = self.C.shape[1]
        self.mol, self.auxmol = mycc.mol, auxmol
        self.ri = dfmp2_grad._RI(mycc.mol, auxmol)
        self.B = self.ri.fit(self.ri.raw(self.C, self.C))[0]
        self.naux = self.B.shape[-1]
        self._bs = None

    def mo4(self, s1, s2, s3, s4):
        """(pq|rs) for four slices of the active MOs, chemists' order."""
        x = self.B[s1, s2]
        y = self.B[s3, s4]
        out = x.reshape(-1, self.naux) @ y.reshape(-1, self.naux).T
        return out.reshape(x.shape[:2] + y.shape[:2])

    def _basis(self, vhfopt):
        """B in vhfopt's (sorted, cartesian) AO basis, (naux, n, n).

        The loops only ever contract that basis with vhfopt.coeff (the
        orbitals, the AO intermediates and the AO results all pass through
        it), so B_s = P^T B P with P vhfopt.coeff's left inverse gives the
        fitted integrals of every contraction they form."""
        key = id(vhfopt)
        if self._bs is not None and self._bs[0] == key:
            return self._bs[1]
        self._bs = None
        nao = self.mol.nao
        eye = cp.eye(nao)
        b = self.ri.fit(self.ri.raw(eye, eye))[0]          # (nao, nao, P)
        p = cp.linalg.pinv(cp.asarray(vhfopt.coeff))       # (nao, n)
        n = p.shape[1]
        b = b.reshape(nao, -1)
        b = (p.T @ b).reshape(n, nao, -1)
        bs = cp.empty((self.naux, n, n))
        for q0, q1 in lib.prange(0, self.naux, max(1, self.naux // 8)):
            x = cp.ascontiguousarray(b[:, :, q0:q1].transpose(2, 0, 1))
            bs[q0:q1] = (x.reshape(-1, nao) @ p).reshape(q1 - q0, n, n)
        b = None
        self._bs = (key, bs)
        return bs

    def fill(self, eri, strides, offsets, vhfopt, group_id):
        """``ccsd_incore._fill_eri_block`` with fitted integrals: for the
        shell-pair group group_id = (k block, l block), (ij|kl) for all
        i, j at eri[(i-o0) s0 + (j-o1) s1 + (k-o2) s2 + (l-o3) s3]."""
        bs = self._basis(vhfopt)
        n = bs.shape[1]
        cp_idx, cp_jdx = np.tril_indices(len(vhfopt.uniq_l_ctr))
        lo = vhfopt.l_ctr_offsets
        ao_loc = vhfopt.mol.ao_loc
        cpk, cpl = cp_idx[group_id], cp_jdx[group_id]
        k0, k1 = int(ao_loc[lo[cpk]]), int(ao_loc[lo[cpk + 1]])
        l0, l1 = int(ao_loc[lo[cpl]]), int(ao_loc[lo[cpl + 1]])
        assert offsets[0] == 0 and offsets[1] == 0
        assert offsets[2] == k0 and offsets[3] == l0
        from electrolites.fastccsd import _avail
        nk, nl = k1 - k0, l1 - l0
        view = cp.lib.stride_tricks.as_strided(
            eri, shape=(n, n, nk, nl),
            strides=tuple(int(s) * 8 for s in strides))
        # one shell-pair group spans every shell of two angular-momentum
        # classes (tens of GB at 400 AOs): filled in k slices of at most
        # ~2 GB of temporaries
        step = int(max(1, min(nk, min(2e9, .05 * _avail()) / (8 * n * n * nl))))
        b2 = bs.reshape(self.naux, n * n)
        for ka in range(0, nk, step):
            kb = min(nk, ka + step)
            kl = cp.ascontiguousarray(bs[:, k0 + ka:k0 + kb, l0:l1])
            t = b2.T @ kl.reshape(self.naux, -1)
            view[:, :, ka:kb] = t.reshape(n, n, kb - ka, nl)
            t = kl = None
        return eri

    def eris(self, mycc):
        """PySCF ``_ChemistsERIs`` with the fitted blocks the GPU CCSD
        reads (``oooo``, ``ovoo``, ``oovv``, ``ovvo``) on the device."""
        from pyscf.cc import ccsd as pyscf_ccsd
        eris = pyscf_ccsd._ChemistsERIs()
        gmf = mycc._gscf
        dm = gmf.make_rdm1()
        fao = gmf.get_fock(dm=dm)
        eris.mol = mycc.mol
        eris.nocc = no = mycc.nocc
        eris.mo_coeff = self.C
        eris.fock = self.C.T @ fao @ self.C
        eris.mo_energy = eris.fock.diagonal().copy()
        eris.e_hf = float(gmf.energy_tot(dm=dm))
        o, v = slice(0, no), slice(no, self.nact)
        eris.oooo = self.mo4(o, o, o, o)
        eris.ovoo = self.mo4(o, v, o, o)
        eris.oovv = self.mo4(o, o, v, v)
        eris.ovvo = self.mo4(o, v, v, o)
        eris.ovov = eris.ovvo.transpose(0, 1, 3, 2)
        return eris


def _auxmol(mol, auxbasis):
    from pyscf import df
    if auxbasis is None:
        auxbasis = df.make_auxbasis(mol, mp2fit=True)
    return df.make_auxmol(mol, auxbasis)


def _ccsd_class():
    from gpu4pyscf.cc import ccsd_incore
    return ccsd_incore.CCSD


class DFCCSD(_ccsd_class()):
    """Closed-shell DF-CCSD on a GPU4PySCF RHF (exact or DF SCF).

    ``auxbasis`` fits the CC integrals (default: the orbital basis's RI
    basis, PySCF's ``make_auxbasis(mol, mp2fit=True)``, as
    ``pyscf.cc.dfccsd``)."""

    _keys = {'auxbasis', 'auxmol', 'converged_lambda', '_gscf',
             '_fastccsd_block_bytes', '_lambda_kind', 'e_t'}

    def __init__(self, mf, frozen=None, auxbasis=None, **kwargs):
        from pyscf.cc import ccsd
        if mf.istype('UHF') or mf.istype('ROHF') or mf.istype('KohnShamDFT'):
            raise NotImplementedError('DFCCSD: RHF references only')
        if getattr(mf, 'device', 'cpu') != 'gpu':
            mf = mf.to_gpu()
        # GPU4PySCF's CCSD keeps a host copy of the SCF as _scf (and warns
        # that a DF SCF gets a conventional CCSD); the device one is _gscf
        ccsd.CCSD.__init__(self, mf.to_cpu(), frozen=frozen, **kwargs)
        self._gscf = mf
        self.auxbasis = auxbasis
        self.auxmol = _auxmol(mf.mol, auxbasis)
        self._df = None
        self.converged_lambda = False

    def _build_df(self):
        if self._df is None:
            self._df = _DFInts(self, self.auxmol)
        return self._df

    def reset(self, mol=None):
        self._df = None
        self._eom_vvvv = None
        self._fastccsd_vhfopt = self._fastccsd_eri = None
        return super().reset(mol)

    def ccsd(self, t1=None, t2=None, eris=None):
        from electrolites import fastccsd
        assert self.mo_coeff is not None and self.mo_occ is not None
        if self.verbose >= logger.WARN:
            self.check_sanity()
        self.dump_flags()
        self.e_hf = self.get_e_hf()
        fastccsd._stack0()
        pool = cp.get_default_memory_pool()
        pool.set_limit(fraction=1.0)
        with cp.cuda.using_allocator(pool.malloc):
            df = self._build_df()
            # AO-direct ladder blocks of at most ~4 GB (6 % of the free
            # memory): the fitted integrals share the device with them
            from electrolites.fastccsd import _avail
            self._fastccsd_block_bytes = min(4e9, .06 * _avail())
            if eris is None:
                eris = df.eris(self)
            self.converged, self.e_corr, self.t1, self.t2 = fastccsd.kernel(
                self, eris, t1, t2, max_cycle=self.max_cycle,
                tol=self.conv_tol, tolnormt=self.conv_tol_normt,
                verbose=self.verbose, callback=self.callback)
        self._fastccsd_eri = None
        pool.free_all_blocks()
        self._finalize()
        return self.e_corr, self.t1, self.t2

    def solve_lambda(self, t1=None, t2=None, l1=None, l2=None, eris=None):
        from electrolites import ccsd_lambda_gpu
        self._build_df()
        self.converged_lambda, self.l1, self.l2 = ccsd_lambda_gpu.kernel(
            self, t1, t2, l1, l2, max_cycle=self.max_cycle,
            tol=self.conv_tol_normt, verbose=self.verbose)
        self._lambda_kind = 'ccsd'
        return self.l1, self.l2

    def ccsd_t(self, t1=None, t2=None, eris=None):
        """DF-CCSD(T) energy correction: the GPU (T) of
        ``electrolites.ccsd_t`` on the fitted integrals."""
        from electrolites import ccsd_t
        self._build_df()
        return ccsd_t.kernel(self, t1, t2, self.verbose)

    def Gradients(self, ccsd_t=False):
        """The DF-CCSD gradient, or with ``ccsd_t=True`` the DF-CCSD(T)
        gradient (``dfccsd_t``)."""
        g = Gradients(self)
        g.ccsd_t = ccsd_t
        return g

    nuc_grad_method = Gradients

    def eomee_grad(self, index=None, *, core=None, **kwargs):
        """Analytic singlet excited-state gradient. Use core for cvs_grad.kernel."""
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


# ------------------------------------------------------------ gradient
def _densities(mycc):
    """(gamma, Gamma) over the active MOs: the CCSD response densities with
    E_corr = sum f_pq gamma_pq + 1/2 sum (pq|rs) Gamma_pqrs (gamma without
    the reference, Gamma without its separable part). Dense nact^4."""
    from electrolites import ccsd_rdm_gpu
    from electrolites.adc_gpu import _DictH5
    m = ccsd_rdm_gpu._mod()
    t1, t2, l1, l2 = ccsd_rdm_gpu._amps(mycc, None, None, None, None)
    d1 = m._gamma1_intermediates(mycc, t1, t2, l1, l2)
    gam = m._make_rdm1(mycc, d1, with_frozen=False, with_mf=False)
    d2 = m._gamma2_outcore(mycc, t1, t2, l1, l2, _DictH5(), False)
    Gam = m._make_rdm2(mycc, d1, d2, with_dm1=False, with_frozen=False)
    return cp.asarray(gam), cp.asarray(Gam)


def _gamma1(mycc, t1, t2, l1, l2, tri=None):
    from electrolites import ccsd_rdm_gpu
    m = ccsd_rdm_gpu._mod()
    d1 = m._gamma1_intermediates(mycc, t1, t2, l1, l2)
    if tri is not None:     # (T): ccsd_t_rdm_slow, for_grad=True
        doo, dov, dvo, dvv = d1
        d1 = (doo - .5 * tri['goo'], dov, dvo + tri['dvo'],
              dvv + .5 * tri['gvv'])
    return cp.asarray(m._make_rdm1(mycc, d1, with_frozen=False,
                                   with_mf=False))


def _gamma_P(mycc, t1, t2, l1, l2, c, log=None, tri=None):
    """g^P_pq = sum_rs Gamma_pqrs c^P_rs over the active MOs, (n, n, P), and
    the response 1-RDM, without forming the 2-RDM.

    PySCF's ``ccsd_rdm._gamma2_outcore`` builds the 2-RDM blocks dovov,
    doovv, dovvo, doooo, dooov (at most o^2 v^2), then dovvv and dvvvv
    in virtual slices; ``_make_rdm2`` places them. Here the first five are
    built whole and contracted with c. dovvv and dvvvv are contracted
    slice by slice as they are built, so neither the o v^3 nor the v^4
    block is stored. Uses that the 2-RDM is symmetric under pq <-> rs and
    under (p <-> q, r <-> s), and that c^P_rs = c^P_sr.

    With D_pqrs = Gamma_qpsr (PySCF's pre-transpose order) and
    h = D c (= g), the blocks are
      h_oo = X + X' + 2 (Y + Y') + Z + Z',  X = doovv c_vv,
             Y = doooo c_oo,  Z = dooov c_ov;
      h_ov = (dovov + dovov^T) c_ov + dovvo c_vo + (dovvo^T c_ov)'
             + dooov^T c_oo + dovvv c_vv;
      h_vv = W + W' + U + U' + 2 (V + V'),  W = doovv^T c_oo,
             U = dovvv^T c_ov,  V = dvvvv c_vv,
    where ' swaps the two orbital indices and ^T swaps the index pairs.

    ``tri`` (``dfccsd_t.lagrangian``) adds the (T) increments: dovov and
    dooov before their contraction, and dovvv already contracted (h_ov,
    u)."""
    ein = cp.einsum
    no, nv = t1.shape
    naux = c.shape[-1]
    o, v = slice(0, no), slice(no, no + nv)
    coo = cp.ascontiguousarray(c[o, o]).reshape(no * no, naux)
    cov = cp.ascontiguousarray(c[o, v]).reshape(no * nv, naux)
    cvo = cp.ascontiguousarray(c[v, o]).reshape(nv * no, naux)
    cvv = cp.ascontiguousarray(c[v, v])

    def sw(x):
        return x.transpose(1, 0, 2)

    # -- pass 1 (PySCF _gamma2_outcore, real amplitudes)
    pvOOv = ein('ikca,jkcb->aijb', l2, t2)
    moo = ein('dljd->jl', pvOOv) * 2
    mvv = ein('blld->db', pvOOv) * 2
    gooov = ein('kc,cija->jkia', t1, pvOOv)
    theta = t2 * 2 - t2.transpose(0, 1, 3, 2)
    pvoOV = ein('ikac,jkbc->aijb', l2, theta)
    theta = None
    pvoOV -= ein('ikca,jkbc->aijb', l2, t2)
    moo += ein('dljd->jl', pvoOV)
    mvv += ein('blld->db', pvoOV)
    gooov -= ein('jc,cika->jkia', t1, pvoOV)
    mia = (ein('kc,ikac->ia', l1, t2) * 2 - ein('kc,ikca->ia', l1, t2))
    mab = ein('kc,kb->cb', l1, t1)
    mij = ein('kc,jc->jk', l1, t1) + moo * .5
    tau = ein('ia,jb->ijab', t1, t1) + t2
    goooo = ein('ijab,klab->ijkl', tau, l2) * .5
    doooo = goooo.transpose(0, 2, 1, 3) * 2 - goooo.transpose(0, 3, 1, 2)
    gooov += ein('ji,ka->jkia', -.5 * moo, t1)
    gooov += ein('la,jkil->jkia', 2 * t1, goooo)
    gooov -= ein('ib,jkba->jkia', l1, tau)
    gooov -= ein('jkba,ib->jkia', l2, t1)
    dooov = gooov.transpose(0, 2, 1, 3) * 2 - gooov.transpose(1, 2, 0, 3)
    gooov = None
    if tri is not None:
        dooov += tri['dooov']

    y = cp.ascontiguousarray(doooo).reshape(no * no, no * no) @ coo
    doooo = None
    y = y.reshape(no, no, naux)
    h_oo = 2 * (y + sw(y))
    dooov = cp.ascontiguousarray(dooov).reshape(no * no, no * nv)
    z = (dooov @ cov).reshape(no, no, naux)
    h_oo += z + sw(z)
    h_ov = (dooov.T @ coo).reshape(no, nv, naux)
    dooov = y = z = None

    # -- pass 2
    goovv = ein('ia,jb->ijab', mia, t1)
    tmp = ein('ijkl,klab->ijab', goooo, tau)
    tmp -= ein('jk,ikab->ijab', mij, tau)
    tmp -= ein('cb,ijac->ijab', mab, t2)
    tmp -= ein('bd,ijad->ijab', mvv * .5, tau)
    tmp += .5 * tau
    tmp += .5 * l2
    goovv += tmp
    tmp = goooo = None
    gOvvO = ein('kiac,jc,kb->iabj', l2, t1, t1)
    gOvvO += pvOOv.transpose(1, 0, 3, 2)
    govVO = ein('ia,jb->iabj', l1, t1)
    govVO -= ein('ikac,jc,kb->iabj', l2, t1, t1)
    govVO += pvoOV.transpose(1, 0, 3, 2)
    dovvo = cp.ascontiguousarray(2 * govVO + gOvvO).reshape(no * nv,
                                                             nv * no)
    doovv = cp.ascontiguousarray((-2 * gOvvO - govVO).transpose(3, 0, 1, 2))
    gOvvO = govVO = None
    h_ov += (dovvo @ cvo).reshape(no, nv, naux)
    h_ov += sw((dovvo.T @ cov).reshape(nv, no, naux))
    dovvo = None
    doovv = doovv.reshape(no * no, nv * nv)
    x = (doovv @ cvv.reshape(nv * nv, naux)).reshape(no, no, naux)
    h_oo += x + sw(x)
    w = (doovv.T @ coo).reshape(nv, nv, naux)
    h_vv = w + sw(w)
    doovv = x = w = None
    tau -= t2 * .5
    goovv += ein('dlib,jlda->ijab', pvOOv, tau)
    goovv -= ein('dlia,jldb->ijab', pvoOV, tau)
    tau = None
    goovv += ein('dlia,jlbd->ijab', pvoOV + pvOOv * .5, t2)
    dovov = goovv.transpose(0, 2, 1, 3) * 2 - goovv.transpose(1, 2, 0, 3)
    goovv = None
    if tri is not None:
        dovov += tri['dovov']
    dovov = cp.ascontiguousarray(dovov).reshape(no * nv, no * nv)
    h_ov += ((dovov + dovov.T) @ cov).reshape(no, nv, naux)
    dovov = None

    # -- pass 3, in slices of the first virtual of gvvvv
    from electrolites.fastccsd import _avail
    blk = int(max(1, min(nv, .25 * _avail() / (8 * (3 * nv ** 3
                                                    + no * nv * nv)))))
    u = cp.zeros((nv, nv, naux))
    vv = cp.zeros((nv, nv, naux))
    cov3 = cov.reshape(no, nv, naux)
    tau = ein('ic,jd->ijcd', t1, t1) + t2
    for p0 in range(0, nv, blk):
        p1 = min(nv, p0 + blk)
        n = p1 - p0
        # gvvvv[a,b,c,d] = sum_ij l2[ijab] tau[ijcd], a in [p0, p1)
        l2p = cp.ascontiguousarray(l2[:, :, p0:p1]).reshape(no * no, n * nv)
        gv = (l2p.T @ tau.reshape(no * no, nv * nv)).reshape(n, nv, nv, nv)
        l2p = None
        # dvvvv[a,c,b,d] = gvvvv[a,b,c,d] - gvvvv[a,b,d,c] / 2
        dv = gv - .5 * gv.transpose(0, 1, 3, 2)
        vv[p0:p1] = ein('abcd,bdP->acP', dv, cvv)
        dv = None
        gvovv = ein('adbc,id->aibc', gv, -t1)
        gv = None
        gvovv += ein('akic,kb->aibc', pvoOV[p0:p1], t1)
        gvovv -= ein('akib,kc->aibc', pvOOv[p0:p1], t1)
        gvovv += ein('ja,jibc->aibc', l1[:, p0:p1], t2)
        gvovv += ein('ja,jb,ic->aibc', l1[:, p0:p1], t1, t1)
        gvovv += ein('ba,ic->aibc', mvv[:, p0:p1] * .5, t1)
        gvovv += ein('ja,jibc->aibc', t1[:, p0:p1], l2)
        # dovvv[i,x,a,y] = 2 gvovv[a,i,y,x] - gvovv[a,i,x,y]
        dvp = gvovv.transpose(1, 3, 0, 2) * 2 - gvovv.transpose(1, 2, 0, 3)
        gvovv = None
        h_ov += ein('ixay,ayP->ixP', dvp, cvv[p0:p1])
        u[p0:p1] = ein('ixay,ixP->ayP', dvp, cov3)
        dvp = None
    if tri is not None:
        h_ov += tri['h_ov']
        u += tri['u']
    h_vv += u + sw(u) + 2 * (vv + sw(vv))
    u = vv = None
    g = cp.empty((no + nv, no + nv, naux))
    g[o, o] = h_oo
    g[o, v] = h_ov
    g[v, o] = sw(h_ov)
    g[v, v] = h_vv
    return g


def _triples(mycc, c, log):
    """``dfccsd_t.lagrangian`` on the fitted integrals, with dovvv
    contracted with c."""
    from electrolites import dfccsd_t
    from electrolites.ccsd_t import _fock_mo
    from electrolites.eom_gpu import _on_pool
    df = mycc._build_df()
    no = mycc.nocc
    o, v = slice(0, no), slice(no, df.nact)
    t1, t2 = cp.asarray(mycc.t1), cp.asarray(mycc.t2)
    fock = _fock_mo(mycc, df.C)
    return _on_pool(dfccsd_t.lagrangian)(
        t1, t2, df.mo4(o, v, v, v), df.mo4(o, v, o, o), df.mo4(o, v, o, v),
        fock, c_ov=cp.ascontiguousarray(c[o, v]),
        c_vv=cp.ascontiguousarray(c[v, v]), log=log)


def grad_elec(mycc, z_tol=1e-8, verbose=None, ccsd_t=False, *, _density=None,
              _density_only=False, _core=None):
    """(relaxed correlation density in the MO basis, electronic gradient
    without the nuclear repulsion) of a DF-CCSD.

    With f the SCF Fock matrix, B the fitted integrals and U the orbital
    response,

        E_c = sum_pq gamma_pq f_pq + 1/2 sum_pqrs (pq|rs) Gamma_pqrs,
        g^P_pq = sum_rs Gamma_pqrs c^P_rs,  c = V^-1 (Q|rs),
        X_tp = dE_c/dU_tp = 2 (f gamma)_tp + 2 Y_tp + [p occ] 4 G[gamma]_tp,
        Y_tp = sum_qP (tq|P) g^P_pq,

    G[m] = C^T G_SCF[C m C^T] C the reference's two-electron response.
    The energy is invariant to occupied-occupied and virtual-virtual
    rotations within the active and frozen spaces, so only the
    virtual-occupied rotations (Z-vector) and the frozen-active occupied
    ones (kept canonical) need responses.

    With ``ccsd_t`` the energy is E_CCSD + E(T): ``dfccsd_t.lagrangian``
    gives the (T) sources of the Λ equations (solved again, from the
    current λ, when ``mycc.l1`` is not already the CCSD(T) one) and the
    (T) increments of γ and of the 2-RDM blocks. The full oo and vv
    blocks of the (T) γ carry the dependence on the off-diagonal Fock
    elements of the orbital-invariant (T), so the invariance above still
    holds. The same orbital response then
    applies; ``mycc.e_t`` is set.

    For EOM, _density(c) supplies the complete amplitude-relaxed one-
    and three-index densities before the common orbital response.
    _core adds the occupied orbital constraints of a CVS projector.
    _density_only returns the relaxed and fixed-orbital correlation
    densities in the full MO space before nuclear derivative integrals."""
    import time
    from gpu4pyscf.lib import logger as glog
    mf = mycc._gscf
    mol = mycc.mol
    log = glog.new_logger(mycc, verbose)
    t0 = log.init_timer()
    STATS.clear()
    ts = time.perf_counter()
    if not getattr(mf, 'converged', True):
        log.warn('DF-CCSD gradient: the SCF is not converged; the gradient '
                 'assumes a stationary reference')
    df = mycc._build_df()
    if _density is not None and ccsd_t:
        raise ValueError('cannot combine an external response density and (T)')
    tri = None
    if ccsd_t:
        Ca0 = df.C
        _, c0 = df.ri.fit(df.ri.raw(Ca0, Ca0))
        tri = _triples(mycc, c0, log)
        c0 = None
        mycc.e_t = float(tri['e_t'])
        ts = _stage('triples', ts)
    kind = 'ccsd_t' if ccsd_t else 'ccsd'
    if _density is None and (mycc.l1 is None or getattr(mycc, '_lambda_kind', 'ccsd') != kind):
        from electrolites import ccsd_lambda_gpu
        src = (tri['l1_src'], tri['l2_src']) if ccsd_t else None
        mycc.converged_lambda, mycc.l1, mycc.l2 = ccsd_lambda_gpu.kernel(
            mycc, None, None, mycc.l1, mycc.l2, max_cycle=mycc.max_cycle,
            tol=mycc.conv_tol_normt, verbose=mycc.verbose, source=src)
        mycc._lambda_kind = kind
        ts = _stage('lambda', ts)
    C = cp.asarray(mf.mo_coeff)
    e = cp.asarray(mf.mo_energy)
    occ = cp.asnumpy(mf.mo_occ)
    nocc = int(np.count_nonzero(occ > 0))
    nmo = C.shape[1]
    mask = np.asarray(mycc.get_frozen_mask())
    act = np.where(mask)[0]
    fro_occ = np.where(~mask[:nocc])[0]
    if np.any(~mask[nocc:]):
        raise NotImplementedError('DFCCSD gradient: frozen virtuals')
    Ca = C[:, act]
    Co, Cv = C[:, :nocc], C[:, nocc:]

    ri = df.ri
    raw = ri.raw(Ca, Ca)                                   # (pq|P) raw
    _, c = ri.fit(raw)
    naux = c.shape[-1]
    if _density is not None:
        gam_a, g = _density(c)
    elif getattr(mycc, '_grad_dense', False):              # tests only
        assert tri is None, 'the dense route has no (T) terms'
        gam_a, Gam = _densities(mycc)
        na = len(act)
        g = (Gam.reshape(na * na, na * na) @ c.reshape(na * na, naux))
        g = g.reshape(na, na, naux)
        Gam = None
    else:
        from electrolites import ccsd_rdm_gpu
        t1, t2, l1, l2 = ccsd_rdm_gpu._amps(mycc, None, None, None, None)
        gam_a = _gamma1(mycc, t1, t2, l1, l2, tri)
        # on CuPy's pool: GPU4PySCF's allocator sends the GB-sized slice
        # temporaries to cudaMalloc/cudaFree, which tripled this stage
        from electrolites.eom_gpu import _on_pool
        g = _on_pool(_gamma_P)(mycc, t1, t2, l1, l2, c, log, tri)
        t1 = t2 = l1 = l2 = None
    tri = None
    _density = None
    g = .5 * (g + g.transpose(1, 0, 2))
    t0 = log.timer('CCSD three-index density', *t0)
    ts = _stage('densities', ts)
    ev = .5 * float(cp.vdot(raw, g))
    if not _density_only:
        gt = c.reshape(-1, naux).T @ g.reshape(-1, naux)   # Gt_PQ
    raw = c = None

    # Y_tp = sum_qP (tq|P) g^P_pq, t over all MOs, p active
    rawt = ri.raw(C, Ca)                                   # (t, q, P)
    Y = cp.zeros((nmo, nmo))
    Y[:, act] = cp.einsum('tqP,pqP->tp', rawt, g)
    rawt = None
    if _density_only:
        g = None

    gamma = cp.zeros((nmo, nmo))
    gamma[act[:, None], act] = gam_a
    if _core is not None:
        from ._cvs_orbitals import relax
        relax(gamma, 2 * Y, e, _core[0])
    gop, vop = dfmp2_grad._rhf_response(mf, C, Co, Cv)
    f = cp.diag(e)
    Gg = gop(gamma)
    X = 2 * f @ gamma + 2 * Y
    X[:, :nocc] += 4 * Gg[:, :nocc]
    ef = float(cp.vdot(f, gamma))
    log.debug('DF-CCSD: E_c from densities %.12f (f %.12f, V %.12f)',
              ef + ev, ef, ev)
    mycc._grad_ecorr = ef + ev

    # frozen-active occupied rotations, orbitals kept canonical
    Zf = cp.zeros((nmo, nmo))
    if len(fro_occ):
        ao = act[act < nocc]
        Zf[fro_occ[:, None], ao] = ((X[fro_occ[:, None], ao]
                                     - X[ao[:, None], fro_occ].T)
                                    / (e[fro_occ][:, None] - e[ao][None]))
    Zfs = .5 * (Zf + Zf.T)
    eo, evv = e[:nocc], e[nocc:]
    L = X[nocc:, :nocc] - X[:nocc, nocc:].T
    if len(fro_occ):
        L -= 4 * gop(Zfs)[nocc:, :nocc]
    dia = evv[:, None] - eo[None, :]

    def aop(x):
        return dia * x + 2 * vop(x)
    ts = _stage('lagrangian', ts)
    z, nit = dfmp2_grad._pcg(aop, L, 1 / dia, tol=z_tol, log=log)
    log.debug('Z-vector converged in %d iterations', nit)
    t0 = log.timer('Z-vector', *t0)
    ts = _stage('z_vector', ts)
    Zd = cp.zeros((nmo, nmo))
    Zd[nocc:, :nocc] = z
    Zs = .5 * (Zd + Zd.T)
    prel_mo = gamma - Zs - Zfs
    if _density_only:
        return prel_mo, gamma

    # energy-weighted density W' (E_c^x contains -sum W'_tp S^x_tp)
    Xs = .5 * (X + X.T)
    W = .5 * Xs
    W[nocc:, :nocc] = .5 * (X[:nocc, nocc:].T - z * eo[None, :])
    W[:nocc, nocc:] = W[nocc:, :nocc].T
    if len(fro_occ):
        ao = act[act < nocc]
        wf = .5 * (X[ao[:, None], fro_occ].T
                   - Zf[fro_occ[:, None], ao] * e[ao][None])
        W[fro_occ[:, None], ao] = wf
        W[ao[:, None], fro_occ] = wf.T
    W[:nocc, :nocc] -= 2 * gop(Zs + Zfs)[:nocc, :nocc]
    Wao = C @ W @ C.T
    Wao = .5 * (Wao + Wao.T)
    t0 = log.timer('Lagrangian', *t0)

    gs = mf.nuc_grad_method()
    D = cp.asarray(mf.make_rdm1())
    prel = C @ prel_mo @ C.T
    de = cp.asnumpy(gs.grad_elec())
    de += cp.asnumpy(gs._hcore_energy(prel, Wao))
    de += dfmp2_grad._jk_cross(mf, gs, D, prel, 1., log, prel_mo)
    k3 = dfmp2_grad._AO3c(mol, ri.auxmol)
    gamk = k3.to_kernel(cp.ascontiguousarray(.5 * g.transpose(2, 0, 1)))
    gtk = k3.to_kernel(k3.to_kernel(.5 * gt).T).T
    g = gt = None
    de += k3.grad(Ca, Ca, gamk, gtk)
    log.timer('gradient terms', *t0)
    _stage('derivative_integrals', ts)
    return prel_mo, de


class Gradients(lib.StreamObject):
    """DF-CCSD nuclear gradient (``mycc.Gradients()``); with
    ``ccsd_t = True`` the DF-CCSD(T) gradient (``mycc.Gradients(True)``):
    the (T) source terms enter the Λ equations and the (T) density
    increments the densities (``dfccsd_t``)."""

    _keys = {'z_tol', 'de', 'ccsd_t'}

    def __init__(self, mycc):
        self.base = mycc
        self.mol = mycc.mol
        self.verbose = mycc.verbose
        self.stdout = mycc.stdout
        self.z_tol = 1e-8
        self.ccsd_t = False
        self.de = None

    def kernel(self):
        mycc = self.base
        if mycc.t2 is None:
            mycc.kernel()
        _, de = grad_elec(mycc, self.z_tol, self.verbose, self.ccsd_t)
        self.de = de + self.base._gscf.nuc_grad_method().grad_nuc()
        return self.de

    grad = kernel
