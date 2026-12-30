"""Dense CPU RI-MP2 response on RHF and UHF RIJCOSX references.

This is a molecular small-system implementation with a dense orbital Hessian.
It does not import the GPU gradient implementation or use PySCF's MP2 code.
See docs/M6_COSX_MP2.md for the stationary Lagrangian and conventions.
"""
from dataclasses import dataclass
import numbers

import numpy as np
import scipy.linalg
from pyscf import df, lib, scf
from pyscf.df.df_jk import _DFHF
from pyscf.grad import rhf as rhf_grad

from ._cosx_common import positive_int, unpadded
from ._cosx_cpu import HostExchange, _CPUHF


@dataclass
class COSXMP2Result:
    """Canonical components in hartree and total relaxed gradient in Eh/bohr.

    dm1 is the relaxed total spin-resolved AO density (alpha, beta), including
    the reference. All response outputs are None for with_grad=False.
    """
    e_tot: float
    e_corr: float
    e_os: float
    e_ss: float
    gradient: np.ndarray | None = None
    dm1: np.ndarray | None = None
    residual: float | None = None
    condition: float | None = None


class _ExactK:
    """RI-J / four-center exchange control at the same auxiliary bases."""

    def __init__(self, mol):
        self.mol = mol

    def get_k(self, d):
        ds = d.reshape(-1, self.mol.nao, self.mol.nao)
        k = scf.hf.get_jk(self.mol, ds, with_j=False)[1]
        return k.reshape(d.shape)

    def grad(self, d):
        # Four equivalent orbital-center terms at symmetric fixed D.
        ip = rhf_grad.get_k(self.mol, d)
        return np.array([4 * np.einsum('sxij,sij->x', ip[:, :, i:j], d[:, i:j])
                         for _, _, i, j in self.mol.aoslice_by_atom()])


class _RI:
    """Unwhitened Coulomb fitting and reverse contraction with its derivative."""

    def __init__(self, mol, auxmol):
        self.mol, self.auxmol = mol, auxmol
        self.b = df.incore.aux_e2(mol, auxmol, aosym='s1')
        metric = auxmol.intor_symmetric('int2c2e')
        if np.linalg.cond(metric) > 1e12:
            raise np.linalg.LinAlgError('ill-conditioned RI Coulomb metric')
        self.factor = scipy.linalg.cho_factor(metric, lower=True)

    def fit(self, data):
        b = data.reshape(-1, self.auxmol.nao)
        return scipy.linalg.cho_solve(self.factor, b.T).T.reshape(data.shape)

    def charge(self, d):
        return self.fit(np.einsum('ijP,...ij->...P', self.b, d))

    def j(self, d):
        return np.einsum('ijP,...P->...ij', self.b, self.charge(d))

    def grad(self, gamma, theta):
        """dE = gamma : d(ij|P) + theta : d(P|Q)."""
        mol, aux = self.mol, self.auxmol
        out = np.zeros((mol.natm, 3))
        ip = df.incore.aux_e2(mol, aux, intor='int3c2e_ip1', aosym='s1', comp=3)
        ao = -np.einsum('xijP,ijP->ix', ip, gamma + gamma.transpose(1, 0, 2))
        del ip
        ip = df.incore.aux_e2(mol, aux, intor='int3c2e_ip2', aosym='s1', comp=3)
        pq = -np.einsum('xijP,ijP->Px', ip, gamma)
        del ip
        pq -= np.einsum('xPQ,PQ->Px', aux.intor('int2c2e_ip1'), theta + theta.T)
        for atom, (_, _, i, j) in enumerate(mol.aoslice_by_atom()):
            p, q = aux.aoslice_by_atom()[atom, 2:]
            out[atom] = ao[i:j].sum(axis=0) + pq[p:q].sum(axis=0)
        return out


class _Spin:
    """One spin with occupied and virtual canonical orbital indices."""

    def __init__(self, c, energy, occ, frozen):
        self.c, self.e = c, energy
        if (c.ndim != 2 or c.shape[0] != c.shape[1] or energy.shape != occ.shape
                or c.shape[1] != len(energy) or np.iscomplexobj(c)
                or np.iscomplexobj(energy) or not np.isfinite(c).all()
                or not np.isfinite(energy).all()):
            raise ValueError('need a complete, real, finite canonical orbital basis')
        if not np.isin(occ, (0., 1.)).all():
            raise ValueError('expected integer RHF or UHF occupations')
        self.o = np.flatnonzero(occ)
        self.o = self.o[np.argsort(energy[self.o])]
        self.v = np.flatnonzero(occ == 0)
        if not len(self.v) or frozen >= len(self.o):
            raise ValueError('both spins need active occupied and virtual orbitals')
        self.core, self.i = self.o[:frozen], self.o[frozen:]
        self.co, self.cv = c[:, self.o], c[:, self.v]
        self.d = self.co @ self.co.T
        self.nvo = len(self.o) * len(self.v)
        self.vo = np.ix_(self.v, self.o)
        self.gap = energy[self.v, None] - energy[self.o]
        if self.gap.min() < 1e-7:
            raise ValueError('non-Aufbau or vanishing occupied-virtual gap')
        if frozen and energy[self.i[0]] - energy[self.core[-1]] < 1e-7:
            raise ValueError('gap at frozen-core boundary is too small')

    def transform(self, eri):
        self.b = np.einsum('mi,na,mnP->iaP', self.c[:, self.i], self.cv,
                           eri.b, optimize=True)
        self.w = eri.fit(self.b)
        self.gamma = np.zeros_like(self.b)
        self.p = np.zeros_like(self.c)

    def accumulate(self, t, factor):
        """Occupied/virtual Hylleraas density in full MO indices."""
        self.p[np.ix_(self.i, self.i)] -= factor * np.einsum(
            'iajb,kajb->ik', t, t, optimize=True)
        self.p[np.ix_(self.v, self.v)] += factor * np.einsum(
            'iajb,icjb->ac', t, t, optimize=True)

    def orbital(self, eri):
        """Derivative of the fitted two-electron numerator with dC = C U."""
        ci = self.c[:, self.i]
        y = np.zeros_like(self.c)
        y[:, self.i] = np.einsum('mp,na,mnQ,iaQ->pi', self.c, self.cv,
                                 eri.b, self.gamma, optimize=True)
        y[:, self.v] = np.einsum('mi,np,mnQ,iaQ->pa', ci, self.c, eri.b,
                                 self.gamma, optimize=True)
        self.y = y
        if len(self.core):
            # Enforce stationarity at the inactive/active occupied boundary.
            fi = np.ix_(self.core, self.i)
            delta = self.e[self.core, None] - self.e[self.i]
            self.p[fi] = -.5 * (y - y.T)[fi] / delta
            self.p[np.ix_(self.i, self.core)] = self.p[fi].T

    def lagrange(self, gp):
        # dF_MO contains U^T eps + eps U and the response to dD.
        lag = self.y + 2 * self.e[:, None] * self.p
        lag[:, self.o] += 2 * self.c.T @ gp @ self.co
        return lag


def _pairs(a, b, with_grad):
    """Opposite spin once, same spin once per channel."""
    same = a is b
    v = np.einsum('iaP,jbP->iajb', a.b, b.w, optimize=True)
    delta = -a.gap[:, len(a.core):].T
    delta = delta[:, :, None, None] - b.gap[:, len(b.core):].T
    if same:
        v -= v.transpose(0, 3, 2, 1).copy()
    t = v / delta
    e = np.einsum('iajb,iajb->', v, t) * (.25 if same else 1.)
    if with_grad:
        a.accumulate(t, .5 if same else 1.)
        a.gamma += 2 * np.einsum('iajb,jbP->iaP', t, b.w, optimize=True)
        if not same:
            b.accumulate(t.transpose(2, 3, 0, 1), 1.)
            b.gamma += 2 * np.einsum('iajb,iaP->jbP', t, a.w, optimize=True)
    return float(e)


def _response(spins, restricted, coul, exchange, block):
    """Build the finite symmetric CPHF matrix in batches and solve once."""
    independent = spins[:1] if restricted else spins
    n = sum(s.nvo for s in independent)

    def action(dms):
        if restricted:
            v = coul.j(2 * dms[0]) - exchange.get_k(dms[0])
            return v, v
        j = coul.j(dms[0] + dms[1])
        k = exchange.get_k(np.stack(dms))
        return j - k[0], j - k[1]

    def lagrangians():
        g = action([s.c @ s.p @ s.c.T for s in independent])
        return [s.lagrange(v) for s, v in zip(spins, g)]

    def drive(ls):
        return np.concatenate([.5 * (lag - lag.T)[s.vo].ravel()
                               for s, lag in zip(independent, ls)])

    rhs = -drive(lagrangians())
    a = np.diag(np.concatenate([s.gap.ravel() for s in independent]))
    for p0, p1 in lib.prange(0, n, block):
        e = np.zeros((p1 - p0, n))
        e[np.arange(p1 - p0), np.arange(p0, p1)] = 1.
        trial = []
        i = 0
        for s in independent:
            t = e[:, i:i + s.nvo].reshape((-1,) + s.gap.shape)
            d = s.cv @ t @ s.co.T
            trial.append(d + d.transpose(0, 2, 1))
            i += s.nvo
        i = 0
        for s, g in zip(independent, action(trial)):
            z = (s.cv.T @ g @ s.co).reshape(p1 - p0, s.nvo)
            a[i:i + s.nvo, p0:p1] += z.T
            i += s.nvo
    if np.max(abs(a - a.T)) > 1e-9:
        raise RuntimeError('COSX response matrix lost self-adjointness')
    eig, u = scipy.linalg.eigh(a)
    condition = float(np.max(abs(eig)) / max(1e-30, np.min(abs(eig))))
    if np.min(abs(eig)) < 1e-9 or condition > 1e10:
        raise np.linalg.LinAlgError('ill-conditioned COSX orbital response')
    z = u @ ((u.T @ rhs) / eig)
    i = 0
    for s in spins:
        t = z[i:i + s.nvo].reshape(s.gap.shape)
        s.p[s.vo] = t
        s.p[np.ix_(s.o, s.v)] = t.T
        if not restricted:
            i += s.nvo
    ls = lagrangians()
    # Include the other orbital sectors and any frozen boundary here.
    residual = float(max(abs(lag - lag.T).max() for lag in ls))
    if residual > 1e-8:
        raise RuntimeError(f'COSX MP2 orbital residual is {residual:g}')
    return ls, residual, condition


def _explicit_gradient(mf, spins, ls, eri, coul, exchange):
    """Differentiate at fixed AO densities, including the Pulay term."""
    mol = mf.mol
    dm = sum(s.d for s in spins)
    ps = np.stack([s.c @ s.p @ s.c.T for s in spins])
    p = ps.sum(axis=0)
    h1 = rhf_grad.hcore_generator(mf.nuc_grad_method())
    out = rhf_grad.grad_nuc(mol)
    w = np.zeros_like(dm)
    for s, lag in zip(spins, ls):
        w += .5 * s.c @ lag @ s.c.T
        w += (s.co * s.e[s.o]) @ s.co.T
    s1 = mol.intor('int1e_ipovlp')
    for atom, (_, _, i, j) in enumerate(mol.aoslice_by_atom()):
        out[atom] += np.einsum('xij,ij->x', h1(atom), dm + p)
        out[atom] += np.einsum('xij,ij->x', s1[:, i:j], (w + w.T)[i:j])
    # RI-J energy and orbital relaxation share the Coulomb metric.
    vd, vp = coul.charge(dm), coul.charge(p)
    gamma = (dm + p)[:, :, None] * vd + dm[:, :, None] * vp
    theta = -.5 * np.outer(vd, vd) - np.outer(vp, vd)
    out += coul.grad(gamma, theta)
    # K is self-adjoint. T(D+P)-T(P) = T(D)+2<P,K[D]>.
    d = np.stack([s.d for s in spins])
    out -= .5 * (exchange.grad(d + ps) - exchange.grad(ps))
    # Numerator, including both occurrences of the RI fitting basis.
    gamma = np.zeros_like(eri.b)
    theta = np.zeros((eri.auxmol.nao, eri.auxmol.nao))
    for s in spins:
        gamma += np.einsum('mi,na,iaP->mnP', s.c[:, s.i], s.cv,
                           s.gamma, optimize=True)
        theta -= .5 * np.einsum('iaP,iaQ->PQ', s.w, s.gamma, optimize=True)
    out += eri.grad(gamma, theta)
    return out, d + ps


def _validate(mf, frozen):
    exact = isinstance(mf, _DFHF) and mf.only_dfj
    if (not (isinstance(mf, _CPUHF) or exact)
            or not isinstance(mf, (scf.hf.RHF, scf.uhf.UHF))
            or isinstance(mf, scf.rohf.ROHF) or mf.istype('KohnShamDFT')):
        raise TypeError('expected a CPU RIJCOSX or RI-J only RHF or UHF reference')
    if (getattr(mf, 'with_x2c', None) or getattr(mf, 'with_solvent', None)
            or mf.mol.omega or mf.mol.has_ecp_soc()
            or hasattr(mf.mol, 'lattice_vectors')):
        raise NotImplementedError('need a full-range, scalar in-vacuo HF reference')
    if not mf.converged or not np.isfinite(mf.e_tot):
        raise ValueError('converge the HF reference first')
    if not exact:
        if (mf.with_df.grids is None
                or mf.with_df.grids.level != mf.with_df.grids_level_f):
            raise ValueError('converge the COSX SCF on the final grid first')
        if not (mf.with_df._symm_ovlp_fit and mf.with_df.dfj and mf.with_df.optk):
            raise ValueError('expected self-adjoint COSX with direct RI-J')
    if (not isinstance(frozen, numbers.Integral)
            or isinstance(frozen, bool) or frozen < 0):
        raise ValueError('frozen must be a nonnegative occupied count per spin')
    if isinstance(mf, scf.uhf.UHF):
        restricted = False
        orbitals = zip(mf.mo_coeff, mf.mo_energy, mf.mo_occ)
    else:
        restricted = True
        orbitals = [(mf.mo_coeff, mf.mo_energy, mf.mo_occ / 2)] * 2
    spins = [_Spin(c, e, occ, int(frozen)) for c, e, occ in orbitals]
    nelec = mf.mol.nelec if restricted else mf.nelec
    if tuple(len(s.o) for s in spins) != tuple(nelec):
        raise ValueError('occupations disagree with the HF spin electron counts')
    return spins, restricted, exact


def _stationary(mf, spins, coul, exchange):
    # Use the direct integral reference to detect stale orbitals, a different
    # grid or a noncanonical state hidden behind a converged flag.
    h, s = mf.get_hcore(), mf.get_ovlp()
    j = coul.j(sum(sp.d for sp in spins))
    ks = exchange.get_k(np.stack([sp.d for sp in spins]))
    e = mf.mol.energy_nuc()
    for sp, k in zip(spins, ks):
        if np.max(abs(sp.c.T @ s @ sp.c - np.eye(len(s)))) > 1e-8:
            raise ValueError('orbitals are not S-orthonormal')
        f = h + j - k
        if np.max(abs(sp.c.T @ f @ sp.c - np.diag(sp.e))) > 2e-6:
            raise ValueError('tighten COSX SCF or supply canonical orbitals')
        e += .5 * np.sum(sp.d * (h + f))
    if abs(e - mf.e_tot) > 1e-7:
        raise ValueError('the supplied HF energy and direct COSX reference differ')


def cosx_mp2(mf, auxbasis, *, frozen=0, with_grad=True, blocksize=64):
    """Return a COSXMP2Result for a converged CPU cosx() RHF or UHF.

    A density_fit(..., only_dfj=True) reference selects the exact K control.
    auxbasis is the MP2 fit basis, independent of mf.with_df.auxbasis.
    Freeze the lowest frozen occupied orbitals of each spin. The dense
    solver needs a full-rank AO basis and nonsingular RI and response
    matrices. blocksize limits the number of simultaneous CPHF trials.
    Use tight SCF and integral tolerances, for example conv_tol=1e-11.
    """
    blocksize = positive_int(blocksize, 'blocksize')
    spins, restricted, exact = _validate(mf, frozen)
    if with_grad and 'get_hcore' in mf.__dict__:
        raise NotImplementedError('no nuclear derivative for a custom hcore')
    mol = mf.mol
    aux = df.addons.make_auxmol(mol, auxbasis)
    jaux = mf.with_df.auxmol
    if jaux is None:
        jaux = df.addons.make_auxmol(mol, mf.with_df.auxbasis)
    nvar = spins[0].nvo if restricted else sum(s.nvo for s in spins)
    n, naux = mol.nao, max(aux.nao, jaux.nao)
    # Conservative scratch estimate for this deliberately dense implementation.
    size = 8 * (12 * n**2 * naux + 8 * naux**2 + 6 * nvar**2
                + 10 * n**2 * min(blocksize, nvar) + 1536 * n**2)
    if size > mf.max_memory * 1e6:
        raise MemoryError('dense COSX MP2 workspace exceeds mf.max_memory')
    if exact:
        exchange = _ExactK(mol)
    else:
        mode = 'variational' if mf.with_df.variational else mf.with_df.fit_ovlp
        exchange = HostExchange(mol, fit_ovlp=mode, grids=unpadded(mf.with_df.grids))
    coul = _RI(mol, jaux)
    _stationary(mf, spins, coul, exchange)
    eri = _RI(mol, aux)
    for s in spins:
        s.transform(eri)
    eos = _pairs(*spins, with_grad)
    ess = sum(_pairs(s, s, with_grad) for s in spins)
    result = COSXMP2Result(float(mf.e_tot + eos + ess), eos + ess, eos, ess)
    if with_grad:
        for s in spins:
            s.orbital(eri)
        ls, result.residual, result.condition = _response(
            spins, restricted, coul, exchange, blocksize)
        result.gradient, result.dm1 = _explicit_gradient(
            mf, spins, ls, eri, coul, exchange)
    return result
