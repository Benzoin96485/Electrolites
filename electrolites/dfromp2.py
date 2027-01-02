"""High-spin ROHF-based DF-MP2 (RMP2): energy, relaxed density and analytic
nuclear gradient on the GPU. This is roadmap M2, correlation track item 3,
the ROHF half of plan row D01.

The method is RMP2 (Knowles, Andrews, Amos, Handy and Pople, Chem. Phys.
Lett. 186, 130 (1991)), also called ROHF-MBPT(2) (Lauderdale et al., Chem.
Phys. Lett. 187, 21 (1991)). ORCA calls it ROMP2, and this module follows
ORCA's conventions:

- For each spin s, the spin Fock matrix F_s = h + J[D_a + D_b] - K[D_s] is
  diagonalised in the occupied block and in the virtual block of the ROHF
  orbitals. For alpha, the occupied block is the doubly plus singly
  occupied orbitals; for beta, the doubly occupied ones. The result is the
  semicanonical orbitals.
- The frozen core is the lowest semicanonical occupied orbitals of each spin.
- E2 = E_singles + E_doubles:
  - E_singles = sum_s sum_ia |f_s,ia|^2 / (e_i - e_a), over active occupied
    i, from the occupied-virtual Fock block;
  - E_doubles is DF-UMP2 in the semicanonical orbitals.
- Spin-component scaling (``ps``, ``pt``) scales the doubles only.

With exact SCF integrals, the energy matches ORCA 6.1.1's ROHF RI-MP2 to
the 1e-9 Eh it prints, with and without frozen core and with SCS
(``tests/test_dfromp2_grad.py``).

    from gpu4pyscf import scf
    from electrolites.dfromp2 import DFROMP2
    mf = scf.ROHF(mol).density_fit().run()
    mp = DFROMP2(mf, frozen=ncore).run()     # mp.e_corr, mp.e_tot
    g = mp.Gradients().kernel()
    dm = mp.make_rdm1_relaxed(ao_repr=True)  # (2, nao, nao)

Neither PySCF nor GPU4PySCF has ROHF-MP2 gradients. The gradient is
``grad_elec_rohf``; its equations are in docs/M2_ROMP2_GRAD.md.
"""
import time

import numpy as np
import cupy as cp

from pyscf import lib

from electrolites import dfmp2_grad as _g


def _ordered(mf):
    """ROHF orbitals as [doubly | singly | un-occupied], with the column
    permutation and the numbers of doubly and singly occupied orbitals."""
    occ = cp.asnumpy(mf.mo_occ)
    idx = np.concatenate([np.where(occ == 2)[0], np.where(occ == 1)[0],
                          np.where(occ == 0)[0]])
    if len(idx) != len(occ):
        raise ValueError('ROHF occupations must be 0, 1 or 2')
    return (cp.asarray(mf.mo_coeff)[:, idx], idx,
            int(np.count_nonzero(occ == 2)), int(np.count_nonzero(occ == 1)))


def _uhf_like(mf, C, e, nocc):
    """A GPU UHF object holding the semicanonical orbitals, sharing the
    ROHF's integral settings (and DF object). The SCF energy is not
    variational in these orbitals' spin blocks, but everything the
    gradient takes from this object is defined by the densities and the
    occupied/virtual spaces. That includes the SCF gradient, whose
    energy-weighted density sum_s D_s F_s D_s is diagonal in semicanonical
    occupied orbitals."""
    from gpu4pyscf import scf
    from gpu4pyscf.df.df_jk import _DFHF
    umf = scf.UHF(mf.mol)
    if isinstance(mf, _DFHF):
        umf = umf.density_fit(auxbasis=mf.with_df.auxbasis, only_dfj=mf.only_dfj)
        umf.with_df = mf.with_df
    for key in ('verbose', 'stdout', 'max_memory', 'direct_scf_tol'):
        if hasattr(mf, key):
            setattr(umf, key, getattr(mf, key))
    nmo = C[0].shape[1]
    occ = cp.zeros((2, nmo))
    for s in (0, 1):
        occ[s, :nocc[s]] = 1
    umf.mo_coeff = cp.stack(C)
    umf.mo_energy = cp.stack(e)
    umf.mo_occ = occ
    umf.e_tot = mf.e_tot
    umf.converged = True
    return umf


class DFROMP2(lib.StreamObject):
    """RMP2 on a GPU4PySCF ROHF (exact or density-fitted SCF integrals).

    Attributes after ``kernel``:

    - ``e_corr``: E_singles + ps E_os + pt E_ss;
    - ``e_corr_singles``: (alpha, beta) singles energies;
    - ``e_corr_os``, ``e_corr_ss``: the unscaled doubles components;
    - ``e_tot``."""

    def __init__(self, mf, frozen=None, auxbasis=None):
        if not mf.istype('ROHF'):
            raise TypeError('DFROMP2 needs a GPU4PySCF ROHF reference')
        if mf.istype('KohnShamDFT'):
            raise NotImplementedError('DFROMP2: ROKS references')
        self._scf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.frozen = frozen
        self.auxbasis = auxbasis
        self.ps = 1.
        self.pt = 1.
        self.e_corr = None
        self.e_corr_singles = None
        self.e_corr_os = self.e_corr_ss = None

    @property
    def e_tot(self):
        return self._scf.e_tot + self.e_corr

    def _build(self):
        """Semicanonical orbitals, the UHF-like object and its DF-UMP2."""
        from gpu4pyscf.mp import dfump2
        mf = self._scf
        if mf.mo_coeff is None:
            mf.kernel()
        CR, idx, nd, ns = _ordered(mf)
        nmo = CR.shape[1]
        nocc = [nd + ns, nd]
        f = mf.get_fock(dm=mf.make_rdm1())
        FA = [cp.asarray(f.focka), cp.asarray(f.fockb)]
        U, e, C = [], [], []
        for s in (0, 1):
            fm = CR.T @ FA[s] @ CR
            u = cp.zeros((nmo, nmo))
            w = cp.zeros(nmo)
            for b0, b1 in ((0, nocc[s]), (nocc[s], nmo)):
                if b1 > b0:
                    w[b0:b1], u[b0:b1, b0:b1] = cp.linalg.eigh(
                        fm[b0:b1, b0:b1])
            U.append(u)
            e.append(w)
            C.append(CR @ u)
        self._CR, self._idx, self._nd, self._ns = CR, idx, nd, ns
        self._U, self._e, self._C, self._FA = U, e, C, FA
        self._umf = _uhf_like(mf, C, e, nocc)
        self._mp = dfump2.DFUMP2(self._umf, frozen=self.frozen,
                                 auxbasis=self.auxbasis)
        return self

    def kernel(self):
        self._build()
        mp = self._mp
        mp.verbose = 0
        mp.kernel()
        nocc = [self._nd + self._ns, self._nd]
        frz = _g._frozen_occ_u(mp, nocc)
        es = []
        for s in (0, 1):
            act = np.where(~frz[s])[0]
            fm = self._C[s].T @ self._FA[s] @ self._C[s]
            fov = fm[act][:, nocc[s]:]
            t = fov / (self._e[s][act][:, None]
                       - self._e[s][nocc[s]:][None, :])
            es.append(float(cp.vdot(t, fov)))
        self.e_corr_singles = tuple(es)
        self.e_corr_os = float(mp.e_corr_os)
        self.e_corr_ss = float(mp.e_corr_ss)
        self.e_corr = (sum(es) + self.ps * self.e_corr_os
                       + self.pt * self.e_corr_ss)
        lib.logger.note(self, 'RMP2: E_singles = %.12f  E_os = %.12f  '
                        'E_ss = %.12f  E_corr = %.12f  E = %.12f', sum(es),
                        self.e_corr_os, self.e_corr_ss, self.e_corr,
                        self.e_tot)
        return self.e_corr

    def run(self, *args, **kwargs):
        self.kernel()
        return self

    def Gradients(self):
        return Gradients(self)

    nuc_grad_method = Gradients

    def make_rdm1_relaxed(self, ao_repr=False, z_tol=1e-7):
        """The relaxed RMP2 (alpha, beta) one-particle densities, the ROHF
        part included. Returned in the ROHF MO basis (``mf.mo_coeff``'s
        order), or in the AO basis with ``ao_repr``."""
        if self.e_corr is None:
            self.kernel()
        Q = grad_elec_rohf(self, z_tol, with_grad=False)[0]
        nocc = [self._nd + self._ns, self._nd]
        dm = []
        for s in (0, 1):
            d = self._U[s] @ Q[s] @ self._U[s].T
            d[cp.arange(nocc[s]), cp.arange(nocc[s])] += 1
            dm.append(d)
        dm = cp.stack(dm)
        if ao_repr:
            return cp.stack([self._CR @ d @ self._CR.T for d in dm])
        inv = np.argsort(self._idx)
        return dm[:, inv][:, :, inv]


def _spatial(nd, ns, nmo):
    """Index sets of the ROHF rotation classes in [d | s | v] order."""
    return slice(0, nd), slice(nd, nd + ns), slice(nd + ns, nmo)


def _rohf_z(umf, CR, FA, nd, ns, LR, z_tol, log, tag, rhs=None):
    """The ROHF Z-vector of a Lagrangian L = E_ROHF + E_c + 2 lambda . c,
    c the ROHF stationarity conditions (F_a + F_b)_vd, (F_a)_vs, (F_b)_sd
    in the [d | s | v] ROHF orbitals ``CR``. ``LR`` holds per spin the
    vo block of E_c's orbital gradient X - X^T in the ROHF basis (rows:
    that spin's virtuals, columns: its occupieds). lambda solves

        J lambda = -1/2 P^T LR,  J x = sum_s ([F_s, Zr_s(x)] + G_s[Zr]_vo),

    the exact Jacobian of c (PySCF's ROHF Newton Hessian, P^T H_UHF P,
    lacks the vs <-> sd couplings, which are proportional to F_a,vd and do
    not vanish at ROHF stationarity). Returns (Zr per spin: lambda embedded
    symmetrically in that spin's ov blocks of the ROHF basis, PCG
    iterations). The ROHF residual max |c| goes to ``STATS`` and is warned
    about above 1e-5.

    ``rhs`` replaces LR by the [vd, vs, sd] blocks of the spin-summed
    orbital gradient sum_s U_s (X_s - X_s^T) U_s^T in the ROHF basis. The
    two agree when E_c is invariant to every spin's oo and vv rotations;
    a frozen core of ROHF orbitals breaks that for alpha's (s, frozen d)
    rotations, which are occupied-occupied for alpha but enter the sd
    block."""
    STATS = _g.STATS
    nmo = CR.shape[1]
    nocc = [nd + ns, nd]
    d_, s_, v_ = _spatial(nd, ns, nmo)
    nv = nmo - nd - ns
    if rhs is None:
        rhs = [LR[0][:, :nd] + LR[1][ns:], LR[0][:, nd:], LR[1][:ns]]
    shapes = [(nv, nd), (nv, ns), (ns, nd)]
    sizes = [a * b for a, b in shapes]

    def pack(xs):
        return cp.concatenate([x.ravel() for x in xs])

    def unpack(x):
        out, i = [], 0
        for sh, n in zip(shapes, sizes):
            out.append(x[i:i + n].reshape(sh))
            i += n
        return out

    FR = [CR.T @ FA[s] @ CR for s in (0, 1)]
    # the Lagrangian assumes a stationary ROHF; its residual shows up in
    # the redundant-rotation asymmetry of X below
    c_max = max(float(abs(x).max()) if x.size else 0. for x in (
        FR[0][v_, d_] + FR[1][v_, d_], FR[0][v_, s_], FR[1][s_, d_]))
    STATS['max |ROHF orbital gradient|'] = c_max
    if c_max > 1e-5:
        log.warn('%s gradient: the ROHF is not converged (max |orbital '
                 'gradient| %.1e); the gradient error is of that order', tag,
                 c_max)
    CoR = [CR[:, :nocc[s]] for s in (0, 1)]
    CvR = [CR[:, nocc[s]:] for s in (0, 1)]
    _, vopR = _g._uhf_response(umf, [CR, CR], CoR, CvR)

    def spin_blocks(xvd, xvs, xsd):
        return [cp.concatenate([xvd, xvs], axis=1),
                cp.concatenate([xsd, xvd], axis=0)]

    def zr(xs):
        out = []
        for s in (0, 1):
            no = nocc[s]
            z = cp.zeros((nmo, nmo))
            z[no:, :no] = xs[s]
            z[:no, no:] = xs[s].T
            out.append(z)
        return out

    def jop(x):
        xs = spin_blocks(*unpack(x))
        gv = vopR(xs)
        A = 0
        for s, z in enumerate(zr(xs)):
            a = FR[s] @ z - z @ FR[s]
            a[nocc[s]:, :nocc[s]] += gv[s]
            A = A + a
        return pack([A[v_, d_], A[v_, s_], A[s_, d_]])

    dg = [cp.diag(f) for f in FR]
    diag = pack([dg[0][v_][:, None] - dg[0][d_][None, :]
                 + dg[1][v_][:, None] - dg[1][d_][None, :],
                 dg[0][v_][:, None] - dg[0][s_][None, :],
                 dg[1][s_][:, None] - dg[1][d_][None, :]])
    prec = 1 / cp.maximum(diag, 1e-2)
    lam, nit = _g._pcg(jop, -.5 * pack(rhs), prec, tol=z_tol,
                       max_cycle=300, log=log)
    log.debug('%s Z-vector converged in %d iterations', tag, nit)
    return zr(spin_blocks(*unpack(lam))), nit


def grad_elec_rohf(romp, z_tol=1e-7, verbose=None, with_grad=True):
    """Electronic RMP2 gradient. Returns ([Q_a, Q_b] relaxed difference
    densities in the semicanonical MO bases, the gradient, E2).

    The Lagrangian is L = E_ROHF + E2 + 2 lambda . c, with c the ROHF
    stationarity conditions (F_a + F_b)_vd, (F_a)_vs and (F_b)_sd.

    - Per spin, E2 couples to the spin Fock matrix through Q_E2 = P - Zf.
      P holds the doubles' oo/vv blocks and the singles' t (ov) and +-t t
      (oo/vv). Zf is the frozen-core term,
      Zf_fk = (2 [F, P]_fk + Y_fk) / (e_f - e_k).
    - E2 couples to the three-index integrals through Gamma (Y, Z as in
      ``grad_elec_uhf``).
    - With X_s = 2 F_s Q_s + 2 G_s[Q] n_s + X_Gamma,s, the orbital gradient
      of any such term is X - X^T. Its spatial ROHF gradient is the sum over
      spins in the ROHF basis.
    - lambda solves J lambda = -1/2 P^T (X_E2 - X_E2^T)_vo, where J is the
      exact Jacobian of c in its commutator form, sum_s ([F_s, Zr_s] +
      G_s[Zr]_vo). PySCF's ROHF Newton Hessian (P^T H_UHF P) lacks the
      vs <-> sd couplings, which are proportional to F_a,vd and do not vanish
      at ROHF stationarity.
    - The total Q = Q_E2 + Zr(lambda) is the relaxed difference density.
      W = 1/2 sum_s C_s X_s C_s^T. The gradient is the ROHF SCF gradient
      plus Q . (h, J - K)^x + Gamma . (ia|P)^x - W . S^x."""
    from gpu4pyscf.lib import logger
    mf = romp._scf
    mol = romp.mol
    log = logger.new_logger(romp, verbose)
    STATS = _g.STATS
    STATS.clear()
    cp.cuda.Stream.null.synchronize()
    _g._T[0] = time.perf_counter()
    t0 = log.init_timer()
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('RMP2 gradient: solvent models')
    if getattr(romp, '_mp', None) is None:
        romp._build()
    umf, mp = romp._umf, romp._mp
    ps, pt = romp.ps, romp.pt
    CR, nd, ns = romp._CR, romp._nd, romp._ns
    nmo = CR.shape[1]
    nocc = [nd + ns, nd]
    U, e, C, FA = romp._U, romp._e, romp._C, romp._FA
    Fsc = [C[s].T @ FA[s] @ C[s] for s in (0, 1)]
    frz = _g._frozen_occ_u(mp, nocc)
    act = [np.where(~f)[0] for f in frz]
    fro = [np.where(f)[0] for f in frz]
    Co = [C[s][:, :nocc[s]] for s in (0, 1)]
    Cv = [C[s][:, nocc[s]:] for s in (0, 1)]
    Ca = [C[s][:, act[s]] for s in (0, 1)]
    ev = [e[s][nocc[s]:] for s in (0, 1)]
    ea = [e[s][act[s]] for s in (0, 1)]

    # doubles: amplitudes, P, Gamma (as grad_elec_uhf)
    ri = _g._RI(mol, mp.auxmol)
    B, cf = [], []
    for s in (0, 1):
        b, c = ri.fit(ri.raw(Ca[s], Cv[s]))
        B.append(b)
        cf.append(c)
    e_os, poo_a, pvv_a, gam_a, poo_b, pvv_b, gam_b = _g._os_terms(
        B[0], cf[0], ea[0], ev[0], B[1], cf[1], ea[1], ev[1], ps)
    poo, pvv, gam = [poo_a, poo_b], [pvv_a, pvv_b], [gam_a, gam_b]
    gam_a = gam_b = None
    e2 = e_os
    for s in (0, 1):
        es, po, pv, ga = _g._ss_terms(B[s], cf[s], ea[s], ev[s], pt)
        e2 += es
        poo[s] += po
        pvv[s] += pv
        gam[s] += ga
        po = pv = ga = None
    naux = gam[0].shape[2]
    gt = [.5 * cf[s].reshape(-1, naux).T @ gam[s].reshape(-1, naux)
          for s in (0, 1)]
    B = cf = None
    # singles
    t1 = []
    for s in (0, 1):
        fov = Fsc[s][act[s]][:, nocc[s]:]
        t = fov / (ea[s][:, None] - ev[s][None, :])
        e2 += float(cp.vdot(t, fov))
        t1.append(t)
    t0 = _g._stage(log, 'amplitudes, P, Gamma', t0)

    k3 = _g._AO3c(mol, ri.auxmol)
    gamk, gtk, XG, Y = [], [], [], []
    for s in (0, 1):
        gamk.append(k3.to_kernel(cp.ascontiguousarray(
            gam[s].transpose(2, 0, 1))))
        gam[s] = None
        gtk.append(k3.to_kernel(k3.to_kernel(gt[s]).T).T)
        gt[s] = None
        y, z_ = k3.yz(C[s], Ca[s], Cv[s], gamk[s])
        x = cp.zeros((nmo, nmo))
        x[:, act[s]] = y
        x[:, nocc[s]:] = z_
        XG.append(x)
        Y.append(y)
    t0 = _g._stage(log, 'Y, Z', t0)

    # E2's Fock-coupled density Q_E2 = P - Zf (semicanonical bases)
    QE = []
    for s in (0, 1):
        no, a_ = nocc[s], act[s]
        p = cp.zeros((nmo, nmo))
        p[a_[:, None], a_] = poo[s] - t1[s] @ t1[s].T
        p[no:, no:] = pvv[s] + t1[s].T @ t1[s]
        p[a_, no:] = t1[s]
        p[no:, a_] = t1[s].T
        if len(fro[s]):
            comm = Fsc[s] @ p - p @ Fsc[s]
            ell = 2 * comm[fro[s]][:, a_] + Y[s][fro[s]]
            zf = cp.zeros((nmo, nmo))
            zf[fro[s][:, None], a_] = ell / (e[s][fro[s]][:, None]
                                            - ea[s][None, :])
            p -= .5 * (zf + zf.T)
        QE.append(p)
    gop, _ = _g._uhf_response(umf, C, Co, Cv)
    GE = gop(QE)
    LR = []
    for s in (0, 1):
        no = nocc[s]
        x = 2 * (Fsc[s] @ QE[s]) + XG[s]
        x[:, :no] += 2 * GE[s][:, :no]
        lvo = x[no:, :no] - x[:no, no:].T
        LR.append(U[s][no:, no:] @ lvo @ U[s][:no, :no].T)
    ZR, nit = _rohf_z(umf, CR, FA, nd, ns, LR, z_tol, log, 'RMP2')
    STATS['z iterations'] = nit
    t0 = _g._stage(log, 'Z-vector', t0)
    d_, s_, v_ = _spatial(nd, ns, nmo)
    Q = [QE[s] + U[s].T @ ZR[s] @ U[s] for s in (0, 1)]
    if not with_grad:
        return Q, None, e2
    GQ = gop(Q)
    W = 0
    Xr = 0
    for s in (0, 1):
        no = nocc[s]
        x = 2 * (Fsc[s] @ Q[s]) + XG[s]
        x[:, :no] += 2 * GQ[s][:, :no]
        W = W + C[s] @ x @ C[s].T
        Xr = Xr + U[s] @ x @ U[s].T
    # stationarity check: the antisymmetric part over the non-redundant
    # (vd, vs, sd) and the redundant (within-class) rotations
    A = Xr - Xr.T
    nrm = float(cp.linalg.norm(Xr))
    nonred = float(cp.sqrt(cp.linalg.norm(A[v_, d_]) ** 2
                           + cp.linalg.norm(A[v_, s_]) ** 2
                           + cp.linalg.norm(A[s_, d_]) ** 2))
    STATS['|X - X^T|/|X| non-redundant'] = nonred / nrm
    STATS['|X - X^T|/|X| redundant'] = float(cp.sqrt(max(
        .5 * float(cp.linalg.norm(A)) ** 2 - nonred ** 2, 0.))) / nrm
    A = None
    W = .25 * (W + W.T)
    t0 = _g._stage(log, 'Lagrangian', t0)

    g = umf.nuc_grad_method()
    D = cp.asarray(umf.make_rdm1())
    Q_ao = cp.stack([C[s] @ Q[s] @ C[s].T for s in (0, 1)])
    de = cp.asnumpy(g.grad_elec())                 # the ROHF's own, at D
    de += cp.asnumpy(g._hcore_energy(Q_ao[0] + Q_ao[1], W))
    t0 = _g._stage(log, 'SCF gradient + h1/S terms', t0)
    de += _g._jk_cross_u(umf, g, D, Q_ao, 1., Q)
    t0 = _g._stage(log, 'J/K cross terms', t0)
    for s in (0, 1):
        de += k3.grad(Ca[s], Cv[s], .5 * gamk[s], gtk[s])
    _g._stage(log, 'three-index derivatives', t0)
    return Q, de, e2


class Gradients(lib.StreamObject):
    """``DFROMP2.Gradients()``: the RMP2 nuclear gradient (Hartree/Bohr)."""

    def __init__(self, romp):
        self.base = romp
        self.mol = romp.mol
        self.verbose = romp.verbose
        self.stdout = romp.stdout
        self.de = None
        self.z_tol = 1e-7

    def grad_elec(self):
        romp = self.base
        if romp.e_corr is None:
            romp.kernel()
        return grad_elec_rohf(romp, self.z_tol, self.verbose)[1]

    def grad_nuc(self):
        return self.base._umf.nuc_grad_method().grad_nuc()

    def kernel(self):
        self.de = self.grad_elec() + self.grad_nuc()
        return self.de

    grad = kernel

    @property
    def e_tot(self):
        return self.base.e_tot
