"""Integrals and spaces shared by explicitly correlated (F12) methods.

The correlation factor is a sum of Gaussian geminals,
f(r) = sum_k d_k exp(-a_k r^2), normally a fit of -exp(-gamma r)/gamma.
Three-index integrals (X|O|mu nu) of the kernels O = f, f^2, f/r and
|grad f|^2 need no F12 code in the integral library.  A Gaussian kernel
folded with a solid harmonic Gaussian of the auxiliary basis is again a
solid harmonic Gaussian on the same center, so each integral is a
three-center overlap with a longer contraction.  Equations and sources are
in docs/M5_MP2_F12.md.
"""
import numpy as np
import scipy.linalg
import scipy.optimize

from pyscf import gto, lib, scf
from pyscf.gto import moleintor
from pyscf.scf import _vhf

# Six-Gaussian fits of -exp(-gamma r)/gamma for the exponents recommended with
# cc-pVDZ-F12, cc-pVTZ-F12 and cc-pVQZ-F12, as printed by ORCA 7.  The first is
# in Pavosevic et al. (2016).
_FITS = {
    0.9: ((0.19484589583962, 0.93870383876782, 3.4610351909879, 11.704981225341,
          44.227611965683, 245.37217394251),
         (-0.38377570500573, -0.33340181742606, -0.17539467778418, -0.10064095461445,
          -0.061447591627905, -0.037942550935372)),
    1.0: ((0.22085085170975, 1.0040191396208, 3.6212171889067, 12.162482681393,
          45.855329630661, 254.23458657427),
         (-0.31442480126676, -0.30369575316545, -0.16806968524682, -0.098115813191121,
          -0.060246641336693, -0.037263543140314)),
    1.1: ((0.2477456372991, 1.0712864945433, 3.7869410828988, 12.636394562875,
          47.541758978728, 263.41633218927),
         (-0.2612094867663, -0.27756644696251, -0.16112423042824, -0.095659339919688,
          -0.059069398516972, -0.036596613571818)),
}
_NPRIM = 40     # primitives per libcint shell
LINDEP = 1e-9    # relative eigenvalue cutoff of the fitting metrics with unit diagonal
OPERATORS = 'g', 'f', 'f2', 'gf', 'tau'


def stg6(gamma):
    """Exponents and coefficients of a six-Gaussian -exp(-gamma r)/gamma.

    The tabulated fits minimize int r^2 exp(-2 r^2) (f - f_fit)^2 dr.  Other
    values of gamma solve the same problem (Tew and Klopper,
    doi:10.1063/1.1999632, Eq. 21), starting from the nearest one."""
    if not np.isfinite(gamma) or not .3 <= gamma <= 3:
        raise ValueError('the six-Gaussian fit covers 0.3 <= gamma <= 3')
    near = min(_FITS, key=lambda g: abs(g - gamma))
    a, d = (np.array(x) for x in _FITS[near])
    return (a, d) if abs(near - gamma) < 1e-12 else _refit(gamma, a, d * near / gamma)


def _refit(gamma, a, d):
    x, w = np.polynomial.legendre.leggauss(40)
    edge = np.append(0, np.geomspace(1e-3, 6, 30))
    half = np.diff(edge)[:, None] / 2
    r2 = ((edge[:-1, None] + half + half * x)**2).ravel()
    weight = np.sqrt((half * w).ravel() * r2 * np.exp(-2 * r2))
    target = -np.exp(-gamma * np.sqrt(r2)) / gamma

    def parts(q):
        return np.exp(-np.outer(r2, np.exp(q[:6]))) * weight[:, None]

    def slope(q):
        g = parts(q)
        return np.hstack((-r2[:, None] * np.exp(q[:6]) * q[6:] * g, g))

    fit = scipy.optimize.least_squares(
        lambda q: parts(q) @ q[6:] - target * weight, np.append(np.log(a), d), jac=slope,
        x_scale='jac', xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=1000)
    if not fit.success:
        raise RuntimeError('the geminal fit did not converge')
    return np.exp(fit.x[:6]), fit.x[6:]


def slater_quadrature(gamma, step=.5, tol=1e-8):
    """Systematic expansion of -exp(-gamma r)/gamma: the trapezoidal rule in
    log s for exp(-gamma r) = gamma/(2 sqrt(pi)) int s^(-3/2)
    exp(-gamma^2/(4 s) - s r^2) ds.  Smaller step and tol converge it."""
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('the geminal exponent must be positive')
    x = np.arange(-6, 2 * np.log(1 / tol), step)
    s = gamma**2 * np.exp(x)
    w = step * gamma / (2 * np.sqrt(np.pi)) * np.exp(-.25 * np.exp(-x)) / np.sqrt(s)
    return s[w > tol], -w[w > tol] / gamma


def _pairs(geminal):
    a, d = geminal
    i, j = np.triu_indices(len(a))
    return a[i], a[j], d[i] * d[j] * np.where(i == j, 1., 2.)


def _panels(ratio):
    """Nodes on [0, 1] for int exp(-T t^2) p(t) dt with T up to 30 ratio."""
    edge = [1.]
    while edge[-1]**2 * 30 * ratio > 12:
        edge.append(edge[-1] * .5)
    x, w = np.polynomial.legendre.leggauss(12)
    lo, hi = np.array(edge[1:] + [0.]), np.array(edge)
    half = .5 * (hi - lo)
    return ((lo + half)[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()


def _folded(op, z, ang, geminal):
    """Kernel folded with S_lm exp(-z r^2): exponents e and coefficients
    (c, c2) of S_lm (c + c2 r^2) exp(-e r^2)."""
    a, d = geminal
    if op == 'f' or op == 'f2':
        if op == 'f2':
            a1, a2, d = _pairs(geminal)
            a = a1 + a2
        return z * a / (z + a), d * (np.pi / (z + a))**1.5 * (a / (z + a))**ang, None
    if op == 'tau':
        a1, a2, dd = _pairs(geminal)
        a = a1 + a2
        c = 4 * a1 * a2 * dd * (np.pi / (z + a))**1.5 * (a / (z + a))**ang
        return (z * a / (z + a), c * (1.5 - ang * z / a) / (z + a), c * (z / (z + a))**2)
    e, c = [], []       # gf: 1/r = 2/sqrt(pi) int exp(-u^2 r^2) du
    for ak, dk in zip(a, d):
        t, w = _panels(z / ak)
        ek = z * (ak + z * t**2) / (z + ak)
        e.append(ek)
        c.append(2 * np.pi * dk / (z + ak) * w * (ek / z)**ang)
    return np.concatenate(e), np.concatenate(c), None


class _Folded:
    """Auxiliary shells folded with one kernel, as libcint contractions."""

    def __init__(self, auxmol, op, geminal):
        dims = np.diff(auxmol.ao_loc)
        shells, self.owner = ([], []), ([], [])
        for ib in range(auxmol.nbas):
            ang = auxmol.bas_angular(ib)
            ctr = auxmol._libcint_ctr_coeff(ib)
            rows = [_folded(op, z, ang, geminal) for z in auxmol.bas_exp(ib)]
            e = np.concatenate([r[0] for r in rows])
            for part in (0, 1):
                if rows[0][part + 1] is None:
                    continue
                c = np.concatenate([np.outer(r[part + 1], ctr[p]) for p, r in enumerate(rows)])
                for p0, p1 in lib.prange(0, len(e), _NPRIM):
                    shells[part].append((auxmol.bas_atom(ib), ang, e[p0:p1], c[p0:p1]))
                    self.owner[part].append(ib)
        self.mols = [self._mol(auxmol, s) for s in shells if s]
        self.aux_loc = auxmol.ao_loc
        self.naux = int(dims.sum())
        # column of the unfolded function that each folded function adds to
        self.column = [np.concatenate([np.arange(auxmol.ao_loc[i], auxmol.ao_loc[i + 1])
                                       for i in o]) for o in self.owner if o]

    @staticmethod
    def _mol(auxmol, shells):
        env, ptr = [auxmol._env], auxmol._env.size
        bas = np.zeros((len(shells), gto.BAS_SLOTS), dtype=np.int32)
        for k, (atom, ang, e, c) in enumerate(shells):
            bas[k, [gto.ATOM_OF, gto.ANG_OF, gto.NPRIM_OF, gto.NCTR_OF]] = (
                atom, ang, len(e), c.shape[1])
            bas[k, [gto.PTR_EXP, gto.PTR_COEFF]] = ptr, ptr + e.size
            env += [e, c.T.ravel()]
            ptr += e.size + c.size
        mol = auxmol.copy(deep=False)
        mol._bas, mol._env = bas, np.concatenate(env)
        return mol


def kernel_2c(auxmol, op, geminal):
    """(X|O|Y) over the auxiliary basis."""
    if op == 'g':
        return auxmol.intor('int2c2e')
    f = _Folded(auxmol, op, geminal)
    out = np.zeros((f.naux, f.naux))
    np.add.at(out, f.column[0], gto.intor_cross('int1e_ovlp', f.mols[0], auxmol))
    if op == 'tau':
        # two-center r^2 integral as (Y 1|r^2 X) with a unit function
        unit = gto.fakemol_for_charges(np.zeros((1, 3)), 1.)
        unit._env[unit._bas[0, [gto.PTR_EXP, gto.PTR_COEFF]]] = 0, np.sqrt(4 * np.pi)
        pmol = gto.conc_mol(gto.conc_mol(auxmol, unit), f.mols[1])
        n = auxmol.nbas
        v = moleintor.getints(
            pmol._add_suffix('int3c1e_r2_origk'), pmol._atm, pmol._bas, pmol._env, comp=1,
            aosym='s1', shls_slice=(0, n, n, n + 1, n + 1, pmol.nbas))
        np.add.at(out, f.column[1], np.asarray(v).reshape(f.naux, -1, order='A').T)
    return .5 * (out + out.T)


def kernel_3c(rimol, nbas_obs, auxmol, op, geminal, coeff, nbas_ri=None, max_memory=2000):
    """(X|O|mu x) as [X, mu, x]: mu over the first nbas_ri shells of rimol,
    x over the orbitals coeff, which are expanded in its first nbas_obs
    shells."""
    nbas_ri = rimol.nbas if nbas_ri is None else nbas_ri
    nmu, nobs = rimol.ao_loc[nbas_ri], rimol.ao_loc[nbas_obs]
    out = np.zeros((auxmol.nao, nmu, coeff.shape[1]))
    if op == 'g':
        parts = [(auxmol, 'int3c2e', np.arange(auxmol.nao))]
    else:
        f = _Folded(auxmol, op, geminal)
        parts = list(zip(f.mols, ('int3c1e', 'int3c1e_r2_origk'), f.column))
    for kmol, name, col in parts:
        # one basis list keeps the fake shells next to the orbital basis
        pmol = gto.conc_mol(rimol, kmol)
        name = pmol._add_suffix(name)
        loc = kmol.ao_loc
        size = max(int(np.diff(loc).max()), int(max_memory * 1e6 / 8 / nmu / nobs / 2))
        for k0, k1 in _batches(loc, size):
            v = moleintor.getints(
                name, pmol._atm, pmol._bas, pmol._env, comp=1, aosym='s1',
                shls_slice=(0, nbas_ri, 0, nbas_obs, rimol.nbas + k0, rimol.nbas + k1))
            v = np.asarray(v).reshape(nmu, nobs, -1, order='A')
            v = np.einsum('mnk,nx->kmx', v, coeff, optimize=True)
            np.add.at(out, col[loc[k0]:loc[k1]], v)
    return out


def _batches(loc, size):
    k0, n = 0, len(loc) - 1
    while k0 < n:
        k1 = max(k0 + 1, int(np.searchsorted(loc, loc[k0] + size, side='right')) - 1)
        yield k0, k1
        k0 = k1


def ri_mol(mol, cabs, decontract=True):
    """Orbital basis followed by the CABS functions.  With decontract the
    CABS set also gets the primitives of the orbital basis."""
    if cabs is None and not decontract:
        raise ValueError('an empty CABS set needs decontract=True')
    extra = [mol.decontract_basis(aggregate=False)[0]] if decontract else []
    if cabs is not None:
        extra.append(gto.M(atom=mol._atom, unit='Bohr', basis=cabs, charge=mol.charge,
                           spin=mol.spin, cart=mol.cart, verbose=0))
    ri = mol
    for m in extra:
        # the nuclei belong to the first set only
        m = m.copy(deep=False)
        m._atm = m._atm.copy()
        m._atm[:, gto.CHARGE_OF] = 0
        ri = gto.conc_mol(ri, m)
    return ri


def cabs_orbitals(s, c_obs, tol=1e-8):
    """Orthonormal functions of the RI basis orthogonal to c_obs (CABS+).

    The RI space comes first: canonical orthogonalization of the overlap s
    drops eigenvalues below tol.  The CABS space is the null space of its
    overlap with the orbital basis (Valeev 2004)."""
    if not 0 < tol < 1e-2:
        raise ValueError('CABS threshold outside (0, 1e-2)')
    n, nmo = c_obs.shape
    w, u = scipy.linalg.eigh(s)
    x = u[:, w > tol] / np.sqrt(w[w > tol])
    m = c_obs.T @ s[:n] @ x
    try:
        _, sv, vt = scipy.linalg.svd(m)
    except np.linalg.LinAlgError:       # gesdd can fail for equal singular values
        _, sv, vt = scipy.linalg.svd(m, lapack_driver='gesvd')
    if sv.size < nmo or abs(sv - 1).max() > 1e-5:
        raise ValueError('the RI basis does not span the orbital basis; lower the CABS threshold')
    c = x @ vt[nmo:].T
    c[:n] -= c_obs @ (c_obs.T @ s[:n] @ c)
    ovlp = c.T @ s @ c
    w, u = scipy.linalg.eigh(ovlp)
    return c @ (u / np.sqrt(w)) @ u.T


def ri_fock(rimol, dms):
    """One-electron plus Coulomb matrix and the exchange matrix K of each
    spin density over the RI basis, with four-center integrals.  The Fock
    matrix of a spin is their difference."""
    dms = np.asarray(dms)
    nri, n = rimol.nao, dms.shape[-1]
    dm = np.zeros((len(dms), nri, nri))
    dm[:, :n, :n] = dms
    opt = _vhf._VHFOpt(rimol, 'int2e', 'CVHFnrs8_prescreen', 'CVHFnr_int2e_q_cond',
                       'CVHFnr_dm_cond', direct_scf_tol=1e-14)
    vj, vk = scf.hf.get_jk(rimol, dm, hermi=1, vhfopt=opt)
    return scf.hf.get_hcore(rimol) + vj.sum(axis=0), vk


def ri_fock_df(rimol, dms, auxmol, max_memory=2000):
    """``ri_fock`` for a density-fitted SCF with the fitting basis auxmol."""
    dms = np.asarray(dms)
    n, nri = dms.shape[-1], rimol.nao
    nbas_obs = int(np.searchsorted(rimol.ao_loc, n))
    metric = scipy.linalg.cho_factor(auxmol.intor('int2c2e'), lower=True)
    rho, vk = 0., np.zeros((len(dms), nri, nri))
    for s, dm in enumerate(dms):
        w, u = np.linalg.eigh(dm)
        occ = u[:, w > 1e-10] * np.sqrt(w[w > 1e-10])
        b = kernel_3c(rimol, nbas_obs, auxmol, 'g', None, occ, max_memory=max_memory)
        rho = rho + np.einsum('kmx,mx->k', b[:, :n], occ)
        half = scipy.linalg.solve_triangular(metric[0], b.reshape(len(b), -1), lower=True,
                                             overwrite_b=True).reshape(b.shape)
        for h in half:
            vk[s] += h @ h.T
    rho = scipy.linalg.cho_solve(metric, rho)
    vj = np.zeros((nri, nri))
    pmol = gto.conc_mol(rimol, auxmol)
    loc = auxmol.ao_loc
    size = max(int(np.diff(loc).max()), int(max_memory * 1e6 / 8 / nri**2 / 2))
    for k0, k1 in _batches(loc, size):
        v = moleintor.getints(
            pmol._add_suffix('int3c2e'), pmol._atm, pmol._bas, pmol._env, comp=1, aosym='s2ij',
            shls_slice=(0, rimol.nbas, 0, rimol.nbas, rimol.nbas + k0, rimol.nbas + k1))
        v = np.asarray(v).reshape(nri * (nri + 1) // 2, -1, order='A')
        vj += lib.unpack_tril(v @ rho[loc[k0]:loc[k1]])
    return scf.hf.get_hcore(rimol) + vj, vk


def metric_inverse(m, xp=np):
    """Inverse of a fitting metric.  Eigenvalues below LINDEP of the largest
    one, for a unit diagonal, are dropped."""
    diag = abs(xp.diag(m))
    scale = 1 / xp.sqrt(xp.where(diag > 0, diag, 1.))    # zero without a geminal
    w, u = (scipy.linalg if xp is np else xp.linalg).eigh(m * scale * scale[:, None])
    keep = abs(w) > LINDEP * abs(w).max()
    u = u[:, keep] * scale[:, None]
    return (u / w[keep]) @ u.T


class Fit:
    """Density-fitted (p x|O|q y) in the form C^T M + M^T C.

    fit='robust' uses Coulomb-metric coefficients C and
    M = (X|O|q y) - (X|O|Y) C / 2, with an error quadratic in the fitting
    error of the pair densities.  fit='operator' fits in the metric (X|O|Y)
    of the kernel itself.  Both are the ordinary RI for O = 1/r."""

    def __init__(self, auxmol, geminal, fit='robust'):
        if fit not in ('robust', 'operator'):
            raise ValueError("fit must be 'robust' or 'operator'")
        self.kind = fit
        self.metric = {op: kernel_2c(auxmol, op, geminal) for op in OPERATORS}
        self._inverse, self._coefficients = {}, None

    def solve(self, op, b):
        """Metric inverse of the kernel times b[X, ...]."""
        if op not in self._inverse:
            self._inverse[op] = metric_inverse(self.metric[op])
        return (self._inverse[op] @ b.reshape(len(b), -1)).reshape(b.shape)

    def coulomb(self, b):
        """Coulomb-metric coefficients.  The largest set is kept."""
        if self._coefficients is None or self._coefficients.shape[1] < b.shape[1]:
            self._coefficients = self.solve('g', b)
        return self._coefficients[:, :b.shape[1]]

    def factors(self, op, coulomb, integrals):
        """(C, M) from the three-index integrals of 1/r and of the kernel."""
        if op == 'g' or self.kind == 'operator':
            c = self.coulomb(integrals) if op == 'g' else self.solve(op, integrals)
            return c, .5 * integrals
        c = self.coulomb(coulomb)
        half = .5 * (self.metric[op] @ c.reshape(len(c), -1)).reshape(c.shape)
        return c, integrals - half
