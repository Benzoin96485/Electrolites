"""Canonical CCSD in a self-consistent PCM field.

PTE keeps only the HF field. PTE(S) adds the quadratic energy of the
singles potential. PTES feeds its reaction field back into the amplitude
equations. PTED solves for the full correlated reaction field. See docs/M3_CC_PCM.md for the distinction between two PTES
conventions and the meaning of the dipole.
"""
from dataclasses import dataclass

import numpy as np
from pyscf import scf

from . import cc_magnetic as cm
from . import cc_polarizability as cp
from ._population import host
from .solvent_corr import in_field

__all__ = ['CCSD', 'Result', 'kernel']
_FEEDBACK = {'pte': (0., 0.), 'pte(s)': (0., 1.), 'ptes': (1., 1.), 'ptes-half': (.5, 1.)}
SCHEMES = (*_FEEDBACK, 'pted')


def _norm(*xs):
    return max(float(abs(x).max()) if x.size else 0. for x in xs)


def _sym(x):
    return .5*(x+x.T)


def _density(w, d):
    return [c @ d[w.xp.ix_(i, i)] @ c.T for c, i in zip(w.c, w.index)]


def _singles(w, t1):
    s = w.xp.zeros_like(w.F)
    s[w.nf:w.no, w.no:] = t1
    return _sym(s)


class _Reaction:
    """Symmetrized linear PCM map on packed AO densities, without nuclei."""
    def __init__(self, w, field):
        self.w = w
        n = w.mol.nao
        xp = field.xp
        i, j = xp.tril_indices(n)
        m = len(i)
        # Bound the grid intermediates even if the user requests a fine mesh.
        grids = len(field.pcm.surface['grid_coords'])
        chunk = max(1, min(m, (1 << 21)//(grids+n*n)))
        k = xp.empty((m, m))
        for begin in range(0, m, chunk):
            stop = min(m, begin+chunk)
            part = slice(begin, stop)
            r = xp.arange(stop-begin)
            e = xp.zeros((len(r), n, n))
            weight = xp.where(i[part] == j[part], 1., .5)
            e[r, i[part], j[part]] = e[r, j[part], i[part]] = weight
            v = field.pcm._B_dot_x(e)
            k[part] = .5*(v[:, i, j]+v[:, j, i])
        if not _norm(k-k.T) < 1.e-8:
            raise ArithmeticError('nonsymmetric PCM reaction map')
        self.k = w.xp.asarray(_sym(k) if xp is w.xp else host(_sym(k)))
        self.i, self.j = w.xp.tril_indices(n)
        self.weights = w.xp.where(self.i == self.j, 1., 2.)

    def __call__(self, d):
        w, i, j = self.w, self.i, self.j
        x = _sym(sum(_density(w, d)))
        v = w.xp.empty_like(x)
        v[i, j] = v[j, i] = self.k @ (self.weights*x[i, j])
        return cm._spin_matrix(w, (v, v))


def _canonical(mf):
    """CPU reference used for the initial CC guess and exact AO integrals."""
    if (getattr(mf, 'with_df', None) is not None or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'mm_mol', None) is not None or hasattr(mf.mol, 'lattice_vectors')
            or hasattr(mf, 'xc') or mf.istype('GHF') or mf.istype('ROHF')
            or not (mf.istype('RHF') or mf.istype('UHF'))):
        raise NotImplementedError('requires conventional molecular RHF or UHF with solvent')
    fixed = in_field(mf)
    if fixed.field.xp is np:
        return fixed, fixed.field
    # Conversion of a mixin object may silently discard the fixed field.
    # Copy its effective Hamiltonian, scalar energy and orbitals explicitly.
    m = scf.uhf.UHF(mf.mol) if mf.istype('UHF') else scf.hf.RHF(mf.mol)
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(m, key, np.asarray(host(getattr(fixed, key))))
    m.max_memory, m.converged, m.e_tot = mf.max_memory, True, float(mf.e_tot)
    h, e = host(fixed.get_hcore()), float(fixed.energy_nuc())
    m.get_hcore = lambda *args: h
    m.energy_nuc = lambda *args: e
    return m, fixed.field


def _solve(w, cc, b, matvec, tol):
    vec, sol, res = cp._solve(cc, [b], [0j], tol, w.max_cycle, 120, w.log, matvec=matvec)
    return vec.unpack(sol[0j][0][0]), res


def _right(w, react, alpha):
    """Newton solution, including the derivative of the field with T1."""
    if not alpha:
        return w.cc
    a, t = w.act, w.t
    zero = tuple(w.xp.zeros_like(x) for x in t)

    def operator(x):
        return alpha*react(_singles(w, x))[a, a]

    def jacobian(x):
        v = cc.operator(operator(x[0]))
        return cp._sum(cp._jacobian(cc, x), cp._source(cc, v))

    for step in range(w.max_cycle):
        f = w.F[a, a]+operator(t[0])
        cc = cp._SpinOrbital(w.xp, f, w.V[a, a, a, a], *t, *zero)
        r = cp._residual(cc)
        if _norm(*r) < 1.e-11:
            return cc
        dt, _ = _solve(w, cc, r, jacobian, min(.01, max(1.e-5, _norm(*r))))
        t = cp._sum(t, dt)
    raise RuntimeError('CCSD/PCM amplitudes did not converge')


def _lambda_density(w, cc, left):
    """Normal-ordered one-body density excluding the reference T1 term."""
    g = cm._transformed_one(w.ein, w.xp, cc.t2, *left)
    d = w.xp.zeros_like(w.F)
    d[w.act, w.act] = _sym(cc.P @ g @ cc.Q.T)
    return d


def _pted(w, react):
    """Block iterations for the coupled T and Lambda equations of Eq. (5).

    Hold the current field fixed for one Newton update of T and then
    Lambda. Require stationarity of *both* with the recomputed field.
    """
    a = w.act
    t, left = w.t, w.l
    zero = tuple(w.xp.zeros_like(x) for x in t)
    limit = min(1.e-10, w.tol)
    cc = w.cc

    def algebra(f, t):
        return cp._SpinOrbital(w.xp, f, w.V[a, a, a, a], *t, *zero)

    def transpose(x):
        r = cm._stationarity(cc, *x)
        return tuple(p-q for p, q in zip(r, ref))

    for step in range(w.max_cycle):
        d = _singles(w, t[0])+_lambda_density(w, cc, left)
        v = react(d)
        f = w.F[a, a]+v[a, a]
        cc = algebra(f, t)
        r = cp._residual(cc)
        err = _norm(*r)
        if err >= limit:
            dt, _ = _solve(w, cc, r, None, 1.e-5)
            t = cp._sum(t, dt)
            cc = algebra(f, t)
        b = cm._stationarity(cc, *left)
        lam = _norm(*b)
        if max(err, lam) < limit:
            return cc, left, d, v, max(err, lam)
        if lam >= limit:
            ref = cm._stationarity(cc, *zero)
            dl, _ = _solve(w, cc, b, transpose, 1.e-5)
            left = cp._sum(left, dl)
    raise RuntimeError('CCSD/PTED did not converge with the correlated reaction field')


def _energy(w, t):
    a, v = slice(w.nf, w.no), slice(w.no, None)
    h = w.V[a, a, v, v]
    return float(.25*w.xp.vdot(t[1], h)+.5*w.ein('ia,jb,ijab->', t[0], t[0], h))


@dataclass
class Result:
    """Free energies (Eh), spin-block densities in AO order, and derivatives.

    e_field is the explicit term added to the ordinary projected CC
    energy evaluated with these amplitudes. It is included in e_corr.
    The dipole (e bohr) includes nuclei, without apparent surface charges.
    gradient is dG/dR (Eh/bohr). All result arrays reside on the host.
    """
    scheme: str
    e_ref: float
    e_corr: float
    e_field: float
    residual: float
    dm_unrelaxed: np.ndarray = None
    dm: np.ndarray = None
    gradient: np.ndarray = None
    dipole: np.ndarray = None

    @property
    def e_tot(self):
        return self.e_ref+self.e_corr


class CCSD:
    """Reuse the same polarized reference and PTE guess across several schemes."""

    def __init__(self, mf, *, frozen=0, device=None, tol=1.e-9, max_cycle=100, max_memory=None):
        fixed, field = _canonical(mf)
        if np.shape(fixed.mo_coeff)[-1] != mf.mol.nao:
            raise NotImplementedError('orbital response requires a complete AO space')
        if device is None:
            device = 'cpu' if field.xp is np else 'gpu'
        self.field = field
        self.base = cm.solve(fixed, frozen=frozen, orbitals='unrelaxed', device=device,
                             tol=tol, max_cycle=max_cycle, max_memory=max_memory)
        self.react = _Reaction(self.base.work, field)

    def kernel(self, scheme, *, density=False, gradient=False):
        """Evaluate the free energy. Requesting a gradient implies both densities."""
        name = _scheme(scheme)
        w = self.base.work
        left = None
        if name == 'pted':
            alpha, beta = 1., 1.
            cc, left, s, v, err = _pted(w, self.react)
            # Projecting the effective Hamiltonian gives V.T1. Replace
            # the double counting by -V.d/2, with d the correlated density.
            extra = float(w.xp.vdot(v, _singles(w, cc.t1)-.5*s))
        else:
            alpha, beta = _FEEDBACK[name]
            cc = _right(w, self.react, alpha)
            s = _singles(w, cc.t1)
            v = self.react(s)
            extra = .5*beta*float(w.xp.vdot(v, s))
            err = _norm(*cp._residual(cc))
            if not alpha:
                err = max(err, self.base.residual)
        e = _energy(w, (cc.t1, cc.t2))+extra
        result = Result(name, float(self.base.mf.e_tot), e, extra, err)
        if density or gradient:
            _properties(self, result, cc, s, v, alpha, beta, gradient, left)
        return result


def _scheme(scheme):
    name = str(scheme).lower()
    if name not in SCHEMES:
        raise ValueError(f'unknown scheme, choose one of {SCHEMES}')
    return name


def kernel(mf, scheme, *, density=False, gradient=False, **kw):
    """Run a single scheme. The solvent on the converged RHF or UHF is required."""
    scheme = _scheme(scheme)
    return CCSD(mf, **kw).kernel(scheme, density=density, gradient=gradient)


def _left(w, cc, react, alpha, beta, v):
    """Adjoint at fixed orbitals. The extra field derivative couples T1 and Λ."""
    if not beta:
        return w.l, 0.
    ov = slice(w.nf, w.no), slice(w.no, None)
    ref = cm._stationarity(cc, w.xp.zeros_like(cc.t1), w.xp.zeros_like(cc.t2))
    rhs = ref[0]+(beta-alpha)*v[ov], ref[1]

    def transpose(x):
        r = cm._stationarity(cc, *x)
        t1, t2 = (p-q for p, q in zip(r, ref))
        if alpha:
            t1 += alpha*react(_lambda_density(w, cc, x))[ov]
        return t1, t2

    left, error = _solve(w, cc, rhs, transpose, w.tol)
    residual = _norm(*cp._sum(rhs, transpose(left)))
    if not residual < max(10*w.tol, 1.e-10):
        raise RuntimeError(f'CCSD/PCM adjoint residual {residual:.3g}')
    return left, max(error, residual)


def _orbital(w, react, d, G, s, v, q, alpha):
    """Eliminate frozen-active rotations, then solve the common PCM Hessian."""
    no, nf, xp = w.no, w.nf, w.xp

    def response(p):
        return cm._induced(w, p)+react(p)

    # The occupied projector in the normal-ordered Fock matrix varies as
    # well as the orbitals in the two extra PCM density contractions.
    m = cm._orbital_gradient(w, d, G, w.F, w.V)
    m += alpha*(v @ d-d @ v)+(q @ s-s @ q)
    b = m[no:, :no]+react(d)[no:, :no]
    z = xp.zeros_like(d)
    if nf:
        x = -m[:nf, nf:no]/cm._core_gap(w)
        z[:nf, nf:no], z[nf:no, :nf] = x, x.T
        b += response(z)[no:, :no]
    if len(w.vo):
        h = _orbital_hessian(w, react)
        rhs = b.ravel()[w.vo]
        x = xp.linalg.solve(h, -rhs)
        if not _norm(h @ x+rhs) < max(1.e-10, w.tol):
            raise RuntimeError('singular CCSD/PCM orbital Hessian')
        a, i = no+w.vo//no, w.vo % no
        z[a, i], z[i, a] = x, x
    return d+z


def _orbital_hessian(w, react):
    key = 'pcm', id(react)
    if key not in w.cache:
        # Each rotation changes the reference by |a><i|+|i><a|.
        # The two terms give equal responses in a real AO basis.
        xp = w.xp
        a, i = w.no+w.vo//w.no, w.vo % w.no
        p = xp.zeros((len(i), len(react.i)))
        for c, index in zip(w.c, w.index):
            inv = xp.full(len(w.F), -1, dtype=int)
            inv[index] = xp.arange(len(index))
            keep = inv[a] >= 0
            x, y = c[:, inv[a[keep]]].T, c[:, inv[i[keep]]].T
            p[keep] = .5*(x[:, react.i]*y[:, react.j]+y[:, react.i]*x[:, react.j])
        p *= react.weights
        w.cache[key] = cm._hessian(w, 1)+2*p @ react.k @ p.T
    return w.cache[key]


def _properties(model, result, cc, s, v, alpha, beta, gradient, left):
    w, react = model.base.work, model.react
    if left is None:
        left, err = _left(w, cc, react, alpha, beta, v)
        result.residual = max(result.residual, err)
    corr, G = cm._densities(w.ein, w.xp, cc.t1, cc.t2, *left)
    G = .5*(G+cm._swap(G))
    d = w.xp.zeros_like(w.F)
    d[w.act, w.act] = _sym(corr)
    q = alpha*react(d)+(beta-2*alpha)*v
    # Check the energy evaluated with the stationary Lagrangian.
    e = float(w.xp.vdot(w.F+alpha*v, d))
    e += .25*float(w.xp.vdot(w.V[w.act, w.act, w.act, w.act], G))
    e += (.5*beta-alpha)*float(w.xp.vdot(s, v))
    if not abs(e-result.e_corr) < 1.e-8:
        raise RuntimeError('inconsistent CCSD/PCM Lagrangian')
    result.dm_unrelaxed = cm._ao_density(w, w.occ+d)
    p = _orbital(w, react, d, G, s, v, q, alpha)
    result.dm = cm._ao_density(w, w.occ+p)
    result.dipole = scf.hf.dip_moment(w.mol, result.dm.sum(axis=0), unit='AU', verbose=0)
    if gradient:
        result.gradient = _gradient(model, d, p, G, s, v, q, alpha, beta)


def _ao_two_body(w, G, dm0, p):
    """AO pair density multiplying one half of a chemist's ERI derivative."""
    xp, ein = w.xp, w.ein
    active = [x[x >= w.nf]-w.nf for x in w.index]
    coeff = [c[:, w.nf//2:] for c in w.c]
    out = xp.zeros((w.mol.nao,)*4)
    for c, i in zip(coeff, active):
        for b, j in zip(coeff, active):
            block = G[xp.ix_(i, j, i, j)]
            for x in (c, b, c, b):
                block = ein('abcd,ma->bcdm', block, x)
            out += block.transpose(0, 2, 1, 3)
    for a, b in [(dm0, dm0), (dm0, p), (p, dm0)]:
        out += ein('ij,kl->ijkl', sum(a), sum(b))
        for x, y in zip(a, b):
            out -= ein('il,kj->ijkl', x, y)
    # Only the symmetric part in each AO pair survives. The result
    # is already symmetric under exchange of the two electron labels.
    out = .5*(out+out.transpose(1, 0, 2, 3))
    return .5*(out+out.transpose(0, 1, 3, 2))


def _continuum_gradient(field, d0, p, s, z):
    """Derivative of G[d0]+V[d0].p+B[s].z at fixed AO densities."""
    def convert(d):
        return field.xp.asarray(host(d) if field.xp is np else d)

    d0, p = convert(d0), convert(p)
    g = field.grad(d0, p)
    if z is not None:
        # Polarization identity. Constant and linear terms, including
        # the density-independent CDS energy, cancel in this difference.
        s, z = convert(s), convert(z)
        g += .25*(field.grad(d0+s+z)+field.grad(d0-s-z)
                  - field.grad(d0+s-z)-field.grad(d0-s+z))
    return g


def _gradient(model, d, p, G, s, v, q, alpha, beta):
    w, react = model.base.work, model.react
    a, mol = w.act, w.mol
    di, dp = _density(w, w.occ), _density(w, p)
    total = host(sum(di)+sum(dp))
    # Symmetric coefficient of minus the derivative of the AO metric.
    y = w.F @ (w.occ+p)+(cm._induced(w, p)+react(p)) @ w.occ
    y += alpha*v @ d+q @ s
    y[:, a] += .5*w.ein('pqts,pqrs->tr', w.V[a, a, :, a], G)
    weighted = host(sum(_density(w, _sym(y))))
    two = _ao_two_body(w, G, di, dp)
    # Exact AO derivative integrals on the host. The fourth-rank
    # contractions and orbital response run on the selected device.
    grad = scf.hf.RHF(mol).nuc_grad_method()
    dx, sx = grad.hcore_generator(mol), grad.get_ovlp(mol)
    gx = grad.grad_nuc()
    for atom, (b, e, i, j) in enumerate(mol.aoslice_by_atom()):
        ints = mol.intor('int2e_ip1', comp=3, aosym='s1',
                         shls_slice=(b, e, 0, mol.nbas, 0, mol.nbas, 0, mol.nbas))
        gx[atom] += np.einsum('xij,ij->x', dx(atom), total)
        gx[atom] -= 2*np.einsum('xij,ij->x', sx[:, i:j], weighted[i:j])
        gx[atom] -= 2*host(w.ein('xijkl,ijkl->x', w.xp.asarray(ints), two[i:j]))
    z = sum(_density(w, alpha*d+(.5*beta-alpha)*s)) if beta else None
    gx += _continuum_gradient(model.field, sum(di), sum(dp), sum(_density(w, s)), z)
    return gx
