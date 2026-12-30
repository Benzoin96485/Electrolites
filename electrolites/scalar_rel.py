"""Scalar-relativistic one-electron Hamiltonians (DKH1, DKH2, ZORA, sfX2C1e) for
molecular HF/KS, with finite nuclei and picture-change corrected properties.

DKH and X2C matrices are built from S, T, V and W = <grad i|.V grad j> over the
uncontracted basis, in the orthonormal eigenbasis of T (the p^2 basis).  Every formula is written
once for dual numbers, so its first derivative with respect to a field, a nuclear
property operator or a nuclear position follows without a second implementation.

    from electrolites.scalar_rel import scalar_relativistic, contact_density
    mf = scalar_relativistic(scf.RHF(mol), 'dkh2').run()      # PySCF or GPU4PySCF
    mf.dip_moment(); mf.Gradients().kernel(); contact_density(mf, atoms=[0])

Equations, limits and checks: docs/M6_DKH_ZORA.md.
"""
import numpy as np
from scipy.special import erf

from pyscf import gto, lib
from pyscf.data import nist
from pyscf.dft.gen_grid import Grids
from pyscf.x2c.sfx2c1e import SpinFreeX2CHelper

from electrolites._population import host

__all__ = ['scalar_relativistic', 'ScalarHelper', 'contact_density', 'scaled_zora']

METHODS = ('nr', 'dkh1', 'dkh2', 'zora', 'x2c')
POTENTIALS = ('model', 'sap', 'nuclear')
MODEL_XC = 'lda,vwn'              # Slater exchange and VWN5 correlation
SAP_BASIS = 'sapgrasplarge'
LINDEP = 1e-10
ZORA_GRID = (300, 302)            # radial, angular points per atom


class _Dual:
    """Matrix ``x`` with a batch ``d`` of first derivatives (None: zero)."""

    def __init__(self, x, d=None):
        self.x, self.d = x, d

    def __add__(self, o):
        d = self.d if o.d is None else o.d if self.d is None else self.d + o.d
        return _Dual(self.x + o.x, d)

    def __mul__(self, f):
        return _Dual(self.x * f, None if self.d is None else self.d * f)

    def __sub__(self, o):
        return self + o * -1.

    def __matmul__(self, o):
        d = None if self.d is None else self.d @ o.x
        if o.d is not None:
            d = self.x @ o.d if d is None else d + self.x @ o.d
        return _Dual(self.x @ o.x, d)

    @property
    def T(self):
        # The zero-field scalar matrices are real. The nucleus-orbit
        # perturbation is imaginary and takes a Hermitian adjoint.
        return _Dual(self.x.T, None if self.d is None else self.d.conj().swapaxes(1, 2))


def _function(xp, f, dd, tau):
    """f(T) for diagonal T; ``dd`` holds the divided differences of f."""
    return _Dual(xp.diag(f), None if tau is None else tau * dd)


def _momentum(xp, t, tau):
    """p and 1/p as functions of T = p^2/2."""
    p = xp.sqrt(2 * t)
    dd = 2 / (p[:, None] + p)
    return (_function(xp, p, dd, tau),
            _function(xp, 1 / p, -dd / (p[:, None] * p), tau))


def _dkh_factors(xp, t, tau, c):
    """Free-particle factors and directional derivatives in a fixed gauge."""
    e = c * xp.sqrt(2 * t + c**2)
    dd = 2 * c**2 / (e[:, None] + e)
    a = xp.sqrt(.5 + .5 * c**2 / e)
    ec = e + c**2
    E = _function(xp, e, dd, tau)
    A = _function(xp, a, -.5 * c**2 * dd / (e[:, None] * e * (a[:, None] + a)), tau)
    K = _function(xp, c / ec, -c * dd / (ec[:, None] * ec), tau)
    return e, dd, E, A, A @ K


def _dkh(xp, t, tau, v, w, c, order):
    e, dd, E, A, B = _dkh_factors(xp, t, tau, c)
    ec = e + c**2
    h = _function(xp, 2 * t * c**2 / ec, dd, tau) + A @ v @ A + B @ w @ B
    if order == 1:
        return h
    p, pinv = _momentum(xp, t, tau)
    o = B @ w @ pinv @ A - A @ v @ p @ B
    # first-order rotation y: E y + y E = o
    denom = e[:, None] + e
    y = _Dual(o.x / denom)
    dy = None if o.d is None else o.d
    if tau is not None:
        dy = dy - E.d @ y.x - y.x @ E.d
    y.d = None if dy is None else dy / denom
    yo = y @ o.T
    return h + (yo + yo.T) * .5


class _X2CProjection:
    """Positive-energy subspace in the orthonormal momentum basis.

    The same zero-field decoupling serves all nuclear dipoles and spin
    directions. Magnetic perturbations enter the LS block, electric ones
    enter LL and SS, and either can induce a response of X and R.
    """

    def __init__(self, xp, v, cp_, ss):
        n = len(v)
        self.xp, self.v, self.cp, self.ss = xp, v, cp_, ss
        d = xp.concatenate((xp.concatenate((v, cp_), 1),
                            xp.concatenate((cp_.T, ss), 1)), 0)
        e, u = xp.linalg.eigh(d)
        self.neg, self.pos = u[:, :n], u[:, n:]
        self.e, self._inv_pl = e, None
        self.x = xp.linalg.solve(self.pos[:n].T, self.pos[n:].T).T
        s, self.q = xp.linalg.eigh(xp.eye(n) + self.x.T @ self.x)
        self.s = xp.sqrt(s)
        self.r = (self.q / self.s) @ self.q.T

    def _response(self, ll=None, ls=None, ss=None):
        """Decoupling and normalization with their batched perturbations."""
        n = len(self.x)
        x, r = _Dual(self.x), _Dual(self.r)
        if any(a is not None for a in (ll, ls, ss)):
            nl, ns = self.neg[:n], self.neg[n:]
            pl, ps = self.pos[:n], self.pos[n:]
            m = 0.
            if ll is not None:
                m = nl.T @ ll @ pl
            if ss is not None:
                m = m + ns.T @ ss @ ps
            if ls is not None:
                m = m + nl.T @ ls @ ps + ns.T @ ls.conj().swapaxes(1, 2) @ pl
            if self._inv_pl is None:
                self._inv_pl = self.xp.linalg.inv(pl)
            gap = self.e[n:] - self.e[:n, None]
            x.d = ((ns - self.x @ nl) @ (m / gap)) @ self._inv_pl
            g1 = (x.T @ x).d
            q, s = self.q, self.s
            r.d = q @ ((q.T @ g1 @ q) / -(s[:, None] * s * (s[:, None] + s))) @ q.T
        return x, r

    def project(self, ll=None, ls=None, ss=None):
        """Return the transformed Hamiltonian and its batched perturbations."""
        return self._project(*self._response(ll, ls, ss), ll, ls, ss)

    def _project(self, x, r, ll, ls, ss):
        """Assemble h from a response also used for two-electron derivatives."""
        cpx = _Dual(self.cp, ls) @ x
        return r.T @ (_Dual(self.v, ll) + cpx + cpx.T + x.T @ _Dual(self.ss, ss) @ x) @ r


def _x2c(xp, t, tau, v, w, c):
    p, pinv = _momentum(xp, t, tau)
    ss = pinv @ w @ pinv - _Dual(xp.eye(t.size) * (2 * c**2))
    cp_ = p * c
    return _X2CProjection(xp, v.x, cp_.x, ss.x).project(v.d, cp_.d, ss.d)


class _Transformer:
    """One Hamiltonian over one uncontracted basis: h(S, T, V, W) and dh."""

    def __init__(self, xp, method, c, s, t, v, w):
        self.xp, self.method, self.c = xp, method, c
        s, t, v, w = (xp.asarray(m) for m in (s, t, v, w))
        se, su = xp.linalg.eigh(s)
        keep = se > LINDEP
        self.full = bool(keep.all())
        if self.full:
            # Cholesky with the steepest functions first keeps the digits of the
            # low part of the spectrum when exponents span many decades
            order = xp.argsort(-xp.diag(t) / xp.diag(s))
            low = xp.linalg.cholesky(s[order[:, None], order])
            x = xp.zeros_like(s)
            x[order] = xp.linalg.inv(low).T
        else:
            x = su[:, keep] / xp.sqrt(se[keep])
        self.t, u = xp.linalg.eigh(x.T @ t @ x)
        if float(self.t[0]) <= 0:
            raise ValueError('the kinetic energy matrix is not positive')
        self.b = x @ u
        if self.full:
            # B = P L^-T U. Form its inverse from the same factors.
            self.binv = xp.empty_like(s)
            self.binv[:, order] = (low @ u).T
        else:
            self.binv = self.b.T @ s
        self.v, self.w = (self.b.T @ m @ self.b for m in (v, w))
        self.h = self._run(None, None, None).x
        if self.full:
            # Avoid a round trip of the dominant nonrelativistic core
            # through a potentially ill-conditioned primitive metric.
            delta = self.h - xp.diag(self.t) - self.v
            self.h0 = t + v + self.binv.T @ delta @ self.binv
        else:
            # Here B spans only the retained subspace.
            self.h0 = self.binv.T @ self.h @ self.binv

    def _run(self, tau, v1, w1):
        args = (self.xp, self.t, tau, _Dual(self.v, v1), _Dual(self.w, w1), self.c)
        if self.method in ('dkh1', 'dkh2'):
            return _dkh(*args, order=int(self.method[-1]))
        return _x2c(*args)

    def deriv(self, v1, w1, s1=None, t1=None):
        """First derivatives for batches of perturbed matrices (m, n, n)."""
        xp = self.xp
        bare = xp.asarray(v1)
        v1, w1 = (self.b.T @ m @ self.b for m in (bare, xp.asarray(w1)))
        if s1 is None:
            dh = self._run(None, v1, w1).d
            if self.full:
                return bare + self.binv.T @ (dh - v1) @ self.binv
            return self.binv.T @ dh @ self.binv
        if not self.full:
            raise ValueError('nuclear derivatives need a linearly independent '
                             'uncontracted basis')
        bare = bare + xp.asarray(t1)
        s1, t1 = (self.b.T @ xp.asarray(m) @ self.b for m in (s1, t1))

        # keep the basis orthonormal to first order: b(1 - s1/2)
        def orth(m1, m):
            a = s1 @ m
            return m1 - .5 * (a + a.swapaxes(1, 2))
        tau, dv = orth(t1, xp.diag(self.t)), orth(v1, self.v)
        h1 = self._run(tau, dv, orth(w1, self.w)).d - tau - dv
        a = s1 @ (self.h - xp.diag(self.t) - self.v)
        return bare + self.binv.T @ (h1 + .5 * (a + a.swapaxes(1, 2))) @ self.binv


def _atomic_charges(mol, ia, potential):
    """Fitted electronic charges (q, exponent) and whether they carry a density."""
    if potential == 'model':
        from electrolites._zora_density import table
        z = gto.charge(mol.atom_pure_symbol(ia))
        if z not in table():
            raise ValueError(f'no ZORA model density for {mol.atom_symbol(ia)}')
        exponent, q = table()[z]
        return q, exponent, True
    if potential == 'sap':
        from pyscf.gto.basis import load
        symbol = mol.atom_pure_symbol(ia)
        fit = load(SAP_BASIS, symbol)
        fit = fit[symbol] if isinstance(fit, dict) else fit
        exponent, coeff = np.asarray(fit[0][1:], dtype=float).T
        return -coeff, exponent, False
    return np.zeros(0), np.zeros(0), False


def _smeared(r, charges, exponents, deriv):
    """sum q erf(sqrt(a) r)/r, or its radial derivative."""
    out = np.zeros_like(r)
    for q, a in zip(charges, exponents):
        if deriv:
            out += q * (2 * np.sqrt(a / np.pi) * np.exp(-a * r**2) - erf(np.sqrt(a) * r) / r) / r
        else:
            out += q * erf(np.sqrt(a) * r) / r
    return out


def _model_potential(mol, coords, atoms, potential, deriv=False):
    """ZORA denominator potential on a grid.

    Nuclei, plus fitted atomic screening ('sap'), or plus the Coulomb and LDA (VWN5)
    exchange-correlation potential of the superposed atomic densities ('model').
    ``deriv`` adds the derivatives with respect to the nuclei, (natm, 3, ngrids).
    """
    v, rho = np.zeros(len(coords)), np.zeros(len(coords))
    radial = []
    with_xc = False
    for ia in atoms:
        z = mol.atom_charge(ia)
        if z == 0:
            continue
        d = coords - mol.atom_coord(ia)
        r = np.linalg.norm(d, axis=1).clip(1e-14)
        q, a, dense = _atomic_charges(mol, ia, potential)
        with_xc |= dense and MODEL_XC is not None
        v += _smeared(r, q, a, False)
        if mol._atm[ia, gto.NUC_MOD_OF] == gto.NUC_GAUSS:
            nucleus = [-z], [mol._env[mol._atm[ia, gto.PTR_ZETA]]]
            v += _smeared(r, *nucleus, False)
        else:
            nucleus = None
            v -= z / r
        weight = q * (a / np.pi)**1.5
        if dense:
            rho += weight @ np.exp(-a[:, None] * r**2)
        if deriv:
            dv = _smeared(r, q, a, True)
            dv += z / r**2 if nucleus is None else _smeared(r, *nucleus, True)
            dn = (-2 * a * weight) @ np.exp(-a[:, None] * r**2) if dense else 0 * r
            radial.append((ia, -d.T / r, dv, r * dn))
    fxc = 0.
    if with_xc:
        from pyscf.dft import libxc
        _, vxc, fxc = libxc.eval_xc(MODEL_XC, rho.clip(0), deriv=2)[:3]
        v, fxc = v + vxc[0], np.where(rho > 1e-14, fxc[0], 0.)
    if not deriv:
        return v
    v1 = np.zeros((mol.natm, 3, len(coords)))
    for ia, unit, dv, dn in radial:
        v1[ia] = unit * (dv + fxc * dn)
    return v, v1


def _zora_factor(mol, xyz, atoms, potential, c, deriv=False):
    """V/(4c^2 - 2V), and its derivatives with respect to the nuclei."""
    v = _model_potential(mol, xyz, atoms, potential, deriv)
    v, v1 = v if deriv else (v, None)
    if (v >= 2 * c**2).any():
        raise ValueError('the ZORA model potential exceeds 2c^2')
    f = .5 * v / (2 * c**2 - v)
    return (f, v1 * (c / (2 * c**2 - v))**2) if deriv else f


def _zora_grids(mol, grid):
    grids = Grids(mol)
    grids.atom_grid, grids.prune = grid, None
    return grids


def _zora_correction(xp, mol, potential, one_centre, c, grid, *, norm=False):
    """Quadrature of the differences T[V] - T[0] or Q[V] - Q[0].

    Both operators use the same potential, atomic blocks and grid checks.
    Only a scaled-energy request needs the small-component operator Q.
    """
    grids = _zora_grids(mol, grid)
    n = mol.nao
    out, check = xp.zeros((n, n)), xp.zeros(n)
    everything = (range(mol.natm), (0, mol.nbas), slice(0, n))
    if one_centre:
        table = grids.gen_atomic_grids(mol)
        jobs = []
        for ia, (b0, b1, p0, p1) in enumerate(mol.aoslice_by_atom()):
            if p1 > p0:
                xyz, weights = table[mol.atom_symbol(ia)]
                jobs.append((xyz + mol.atom_coord(ia), weights,
                             ([ia], (b0, b1), slice(p0, p1))))
    else:
        grids.build(with_non0tab=False)
        jobs = [(grids.coords, grids.weights, everything)]
    for coords, weights, (atoms, shells, sl) in jobs:
        nao = sl.stop - sl.start
        block = max(1000, int(4e8 / (24 * nao)))
        for k in range(0, len(weights), block):
            xyz = coords[k:k + block]
            f = _zora_factor(mol, xyz, atoms, potential, c)
            if norm:
                # c²/(2c² - V)² - 1/(4c²), without subtracting close values.
                f = f * (1 + f) / c**2
            f = xp.asarray(f * weights[k:k + block])
            ao = xp.asarray(mol.eval_gto('GTOval_ip', xyz, shls_slice=shells))
            for a in ao:
                out[sl, sl] += a.T @ (a * f[:, None])
                check[sl] += .5 * xp.einsum('gi,gi,g->i', a, a,
                                            xp.asarray(weights[k:k + block]))
    kin = np.diag(mol.intor_symmetric('int1e_kin'))
    # steep functions, which carry the correction, test the radial grid
    if (abs(host(check) - kin) > kin * np.where(kin > 100, 1e-6, 1e-3)).any():
        raise ValueError(f'the ZORA grid {grid} does not integrate the kinetic energy; '
                         'increase grid=(radial, angular)')
    return .5 * (out + out.T)


def _zora_correction_deriv(xp, mol, potential, c, grid):
    """Nuclear derivatives (natm, 3, n, n) of the quadrature in :func:`_zora_correction`.

    The points move with their atom, so weights, basis functions and potential all
    contribute (van Wuellen 1998, eqs 15-20).
    """
    from pyscf.grad.rks import grids_response_cc
    n = mol.nao
    out = xp.zeros((mol.natm, 3, n, n))
    slices = [slice(*s) for s in mol.aoslice_by_atom()[:, 2:]]
    # position of d_x d_y in the second derivatives of GTOval_deriv2
    second = 4 + np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    block = max(500, int(4e8 / (80 * n)))
    for parent, (coords, weights, dweights) in enumerate(
            grids_response_cc(_zora_grids(mol, grid))):
        for k in range(0, len(weights), block):
            sl = slice(k, k + block)
            f, f1 = _zora_factor(mol, coords[sl], range(mol.natm), potential, c, True)
            w = weights[sl]
            ao = xp.asarray(mol.eval_gto('GTOval_sph_deriv2' if not mol.cart
                                         else 'GTOval_cart_deriv2', coords[sl]))
            # a point of its own atom: translation gives d/dr = -sum_B d/dR_B
            f1 = f1 * w
            f1[parent] -= f1.sum(0)
            f1 = xp.asarray(f1 + dweights[..., sl] * f)
            fw = xp.asarray(f * w)
            for x in range(3):
                move = xp.zeros((n, n))
                for y in range(3):
                    move -= ao[second[x, y]].T @ (ao[1 + y] * fw[:, None])
                    for ia in range(mol.natm):
                        out[ia, x] += ao[1 + y].T @ (ao[1 + y] * f1[ia, x][:, None])
                for ia, s in enumerate(slices):
                    own = out[ia, x]
                    own[s] += move[s]
                    own[:, s] += move[s].T
                out[parent, x] -= move + move.T
    return out


class ScalarHelper(lib.StreamObject):
    """Core Hamiltonian, its derivatives and property operators.

    Stored on the mean field as ``with_x2c``, the attribute that PySCF and
    Electrolites already test before they use nonrelativistic operators.

    ``external`` is an optional pair (v, p.v p) over the uncontracted basis that is
    added to the nuclear potential before the transformation (finite fields).
    """

    _keys = {'mol', 'method', 'potential', 'one_centre', 'light_speed', 'grid',
             'external',
             'xp', 'approx', 'basis', 'xuncontract'}

    def __init__(self, mol, method='dkh2', potential=None, one_centre=False,
                 light_speed=None, grid=ZORA_GRID, xp=np):
        method = method.lower()
        if method not in METHODS:
            raise ValueError(f'method must be one of {METHODS}')
        if method == 'zora':
            potential = 'model' if potential is None else potential.lower()
            if potential not in POTENTIALS:
                raise ValueError(f'the ZORA potential must be one of {POTENTIALS}')
        elif potential is not None:
            raise ValueError('potential applies to ZORA only')
        self.method, self.potential, self.one_centre = method, potential, one_centre
        self.light_speed = lib.param.LIGHT_SPEED if light_speed is None else light_speed
        if not np.isfinite(self.light_speed) or self.light_speed <= 0:
            raise ValueError('light_speed must be finite and positive')
        self.grid = tuple(grid)
        self.external = None
        self.xp = xp
        # read by the inherited PySCF get_xmol
        self.approx, self.basis, self.xuncontract = '1e', None, True
        self.verbose, self.stdout = mol.verbose, mol.stdout
        self.reset(mol)

    def reset(self, mol=None):
        if mol is not None:
            _check_mol(mol)
            self.mol = mol
        self._cache = None
        self._built_settings = None
        self._built_nuclei = None
        self._zora_settings = None
        return self

    def _nuclei(self):
        # _atm can alias the uncontracted molecule. Snapshot values, not
        # pointers, ignoring the integral origins in the same environment.
        mol = self.mol
        return tuple(a.tobytes() for a in (
            mol.atom_coords(), mol.atom_charges(), mol._atm[:, gto.NUC_MOD_OF],
            mol._env[mol._atm[:, gto.PTR_ZETA]]))

    def settings(self):
        return dict(method=self.method, potential=self.potential,
                    one_centre=self.one_centre, light_speed=self.light_speed,
                    grid=self.grid)

    def dump_flags(self, verbose=None):
        lib.logger.new_logger(self, verbose).info(
            'scalar-relativistic Hamiltonian %s', self.settings())
        return self

    get_xmol = SpinFreeX2CHelper.get_xmol

    def _external(self, sl=slice(None)):
        if self.external is None:
            return 0., 0.
        return tuple(np.asarray(m)[sl, sl] for m in self.external)

    def _atomic(self, xmol):
        """[(AO slice, transformer, T + V of the block)] for the one-centre form."""
        out = []
        for ia, (b0, b1, p0, p1) in enumerate(xmol.aoslice_by_atom()):
            if p0 == p1:
                continue
            sh, sl = (b0, b1, b0, b1), slice(p0, p1)
            s, t = (xmol.intor(k, shls_slice=sh) for k in ('int1e_ovlp', 'int1e_kin'))
            with xmol.with_rinv_at_nucleus(ia):
                z = -xmol.atom_charge(ia)
                v = z * xmol.intor('int1e_rinv', shls_slice=sh)
                w = z * xmol.intor('int1e_prinvp', shls_slice=sh)
            ve, we = self._external(sl)
            v = v + ve
            tr = _Transformer(self.xp, self.method, self.light_speed, s, t, v, w + we)
            out.append((sl, tr, self.xp.asarray(t + v)))
        return out

    def _build(self):
        """(uncontracted molecule, contraction, transformers, h over xmol)."""
        if self._cache is not None:
            if self._built_nuclei != self._nuclei():
                raise ValueError('nuclei changed since building the Hamiltonian, reset and rerun SCF')
            return self._cache
        xp = self.xp
        xmol, contr = self.get_xmol()
        ve, we = self._external()
        t = xmol.intor_symmetric('int1e_kin')
        v = xmol.intor_symmetric('int1e_nuc') + ve
        if self.method in ('nr', 'zora'):       # external potentials enter as they are
            parts, h = [], xp.asarray(t + v)
            if self.method == 'zora':
                h = h + _zora_correction(xp, xmol, self.potential, self.one_centre,
                                         self.light_speed, self.grid)
                if self._zora_settings is None:
                    self._zora_settings = self.settings()
        elif self.one_centre:
            parts = self._atomic(xmol)
            h = xp.asarray(t + v)
            for sl, tr, nr in parts:
                h[sl, sl] += tr.h0 - nr
        else:
            s = xmol.intor_symmetric('int1e_ovlp')
            w = xmol.intor_symmetric('int1e_pnucp') + we
            parts = _Transformer(xp, self.method, self.light_speed, s, t, v, w)
            h = parts.h0
        self._built_settings = self.settings()
        self._built_nuclei = self._nuclei()
        self._cache = xmol, xp.asarray(contr), parts, h
        return self._cache

    def get_hcore(self, mol=None):
        if mol is not None and mol is not self.mol:
            other = ScalarHelper(mol, xp=self.xp, **self.settings())
            other.external = self.external
            return other.get_hcore()
        _, contr, _, h = self._build()
        return contr.T @ h @ contr

    def zora_norm_matrix(self):
        """Scalar Q[V] in the original AO basis, on the helper's array backend.

        Q = p · c²/(2c² - V)² p. Its expectation in a normalized large
        component is the squared norm of the approximate small component.
        """
        if self.method != 'zora':
            raise ValueError('the small-component metric requires ZORA')
        if self._zora_settings is not None and self.settings() != self._zora_settings:
            raise ValueError('ZORA settings changed since building the Hamiltonian. '
                             'Reset and rerun the SCF before scaling')
        xp, c = self.xp, self.light_speed
        if self._cache is None:
            xmol, contr = self.get_xmol()
            contr = xp.asarray(contr)
        else:
            xmol, contr = self._cache[:2]
        # Keep the complete free-particle term, including interatomic blocks.
        q = xp.asarray(xmol.intor_symmetric('int1e_kin')) / (2 * c**2)
        q += _zora_correction(xp, xmol, self.potential, self.one_centre, c,
                              self.grid, norm=True)
        return contr.T @ q @ contr

    def operator(self, v1, w1):
        """Derivative of the core Hamiltonian for V -> V + x v1.

        ``v1`` and ``w1`` = <grad i|. v1 grad j> are batches over ``get_xmol()[0]``.
        The response of the decoupling transformation is included.
        """
        xp = self.xp
        _, contr, parts, _ = self._build()
        v1, w1 = xp.asarray(v1), xp.asarray(w1)
        if isinstance(parts, _Transformer):
            h1 = parts.deriv(v1, w1)
        else:
            h1 = v1.copy()
            for sl, tr, _ in parts:
                h1[:, sl, sl] += tr.deriv(v1[:, sl, sl], w1[:, sl, sl]) - v1[:, sl, sl]
        return contr.T @ h1 @ contr

    def dipole_operator(self, origin=(0, 0, 0)):
        """(r, <grad i|. r grad j>) over the uncontracted basis."""
        xmol = self.get_xmol()[0]
        with xmol.with_common_orig(origin):
            r = xmol.intor_symmetric('int1e_r')
            w = xmol.intor('int1e_sprsp').reshape(3, 4, xmol.nao, xmol.nao)[:, 3]
        return r, w

    def field_gradient_operator(self, atom):
        """d_a d_b (1/|r - R|) with its contact term, as 9 components of (v, w).

        1/|r - R| is the potential of the Gaussian nucleus where the molecule has one.
        """
        xmol = self.get_xmol()[0]
        n = xmol.nao

        def second(aa, ab):
            aa, ab = (xmol.intor(k, comp=9).reshape(3, 3, n, n) for k in (aa, ab))
            m = aa + aa.transpose(0, 1, 3, 2) + ab + ab.transpose(1, 0, 2, 3)
            return m.reshape(9, n, n)

        with xmol.with_rinv_at_nucleus(atom):
            return (second('int1e_ipiprinv', 'int1e_iprinvip'),
                    second('int1e_ipipprinvp', 'int1e_ipprinvpip'))

    def field_gradient(self, dm, atoms, picture_change=True):
        """Expectation values (len(atoms), 3, 3) of :meth:`field_gradient_operator`."""
        xp = self.xp
        dm = _spin_sum(xp.asarray(dm), self.mol.nao)
        contr = self._build()[1]
        out = []
        if picture_change and self.method == 'zora':
            raise NotImplementedError('no picture-change corrected field gradients or '
                                      'contact densities for ZORA')
        for atom in atoms:
            v, w = self.field_gradient_operator(atom)
            if picture_change:
                m = self.operator(v, w)
            else:
                m = contr.T @ xp.asarray(v) @ contr
            out.append(host(xp.einsum('xij,ji->x', m, dm).real).reshape(3, 3))
        return np.array(out)

    def hcore_deriv_generator(self, mol=None, deriv=1):
        """Function of the atom index that returns dh/dR (3, nao, nao)."""
        if deriv != 1:
            raise NotImplementedError('only first nuclear derivatives are available')
        if mol is not None and mol is not self.mol:
            other = ScalarHelper(mol, xp=self.xp, **self.settings())
            other.external = self.external
            return other.hcore_deriv_generator()
        if self.external is not None:
            raise NotImplementedError('no nuclear derivatives with an external potential')
        full = not (self.one_centre or self.method in ('nr', 'zora'))
        xp = self.xp
        xmol, contr, parts, _ = self._build()
        zora = None
        if self.method == 'zora' and not self.one_centre:
            zora = _zora_correction_deriv(xp, xmol, self.potential, self.light_speed, self.grid)
        integrals = _integral_derivatives(xmol, full)

        def hcore_deriv(ia):
            ds, dt, dv, dw = integrals(ia)
            if full:
                h1 = parts.deriv(dv, dw, ds, dt)
            else:
                h1 = xp.asarray(dv + dt)
                if zora is not None:
                    h1 += zora[ia]
            return contr.T @ h1 @ contr

        return hcore_deriv


def _integral_derivatives(xmol, full=True):
    """Atom-wise S, T, V and p.Vp derivatives before scalar decoupling."""
    s1 = xmol.intor('int1e_ipovlp', comp=3) if full else None
    t1, v1 = (xmol.intor(k, comp=3) for k in ('int1e_ipkin', 'int1e_ipnuc'))
    w1 = xmol.intor('int1e_ippnucp', comp=3) if full else None
    slices = xmol.aoslice_by_atom()

    def sym(m):
        return m + m.transpose(0, 2, 1)

    def own(m, sl):
        out = np.zeros_like(m)
        out[:, sl] = -m[:, sl]
        return sym(out)

    def derivatives(ia):
        sl = slice(*slices[ia, 2:])
        z = -xmol.atom_charge(ia)
        with xmol.with_rinv_at_nucleus(ia):
            dv = z * xmol.intor('int1e_iprinv', comp=3)
            dw = z * xmol.intor('int1e_ipprinvp', comp=3) if full else None
        dv[:, sl] -= v1[:, sl]
        if full:
            dw[:, sl] -= w1[:, sl]
        return own(s1, sl) if full else None, own(t1, sl), sym(dv), sym(dw) if full else None

    return derivatives


def _check_mol(mol):
    if hasattr(mol, 'lattice_vectors'):
        raise ValueError('scalar_relativistic supports molecules only')
    if mol.has_ecp() or getattr(mol, '_pseudo', None):
        raise ValueError('scalar-relativistic Hamiltonians need all electrons (no ECP)')


def _spin_sum(dm, nao):
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    if dm.shape[-1] == 2 * nao:
        dm = dm[:nao, :nao] + dm[nao:, nao:]
    return dm


def _is_gpu(mf):
    return any(k.__module__.startswith('gpu4pyscf') for k in type(mf).__mro__)


class _ScalarSCF:
    """Mean field whose core Hamiltonian comes from ``with_x2c``."""

    __name_mixin__ = 'ScalarRel'
    _keys = {'with_x2c'}

    def __init__(self, mf, helper):
        self.__dict__.update(mf.__dict__)
        self.with_x2c = helper
        self._scalar_reference = None
        if helper.method == 'zora':
            # A previous Hamiltonian supplies an initial guess only.
            self.converged = False
            self._zora_reference = None

    def _finalize(self):
        result = super()._finalize()
        helper = self.with_x2c
        self._scalar_reference = ((helper._built_settings, helper._built_nuclei)
                                  if self.converged and helper.external is None else None)
        if self.with_x2c.method == 'zora':
            # Bind the orbitals to this build. Resetting just the helper and
            # rebuilding hcore must not validate stale orbitals, even if the
            # new settings happen to compare equal to the previous ones.
            self._zora_reference = self.with_x2c._zora_settings if self.converged else None
        return result

    def undo_x2c(self):
        obj = lib.view(self, lib.drop_class(self.__class__, _ScalarSCF))
        del obj.with_x2c
        obj.__dict__.pop('_scalar_reference', None)
        if self.with_x2c.method == 'zora':
            obj.converged = False
            obj.__dict__.pop('_zora_reference', None)
        return obj

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        self.with_x2c.dump_flags(verbose)
        return self

    def reset(self, mol=None):
        helper = self.with_x2c
        # The outer DF converter can copy the original helper back onto
        # the target just before calling reset(). Do not mutate the source.
        if _is_gpu(self) != (helper.xp is not np):
            if helper.external is not None:
                raise NotImplementedError('convert before setting an external potential')
            xp = np
            if _is_gpu(self):
                import cupy as xp
            settings = helper.settings()
            target = self.mol if mol is None else mol
            self.with_x2c = ScalarHelper(target, xp=xp, **settings)
            if helper.method == 'zora':
                valid = (mol is None and self.converged
                         and self._zora_reference is helper._zora_settings
                         and settings == self._zora_reference)
                self.converged = valid
                self.with_x2c._zora_settings = self._zora_reference = settings if valid else None
            return super().reset(mol)
        helper.reset(mol)
        if helper.method == 'zora':
            self.converged = False
            self._zora_reference = None
        return super().reset(mol)

    def get_hcore(self, mol=None):
        h = self.with_x2c.get_hcore(mol)
        if self.istype('GHF'):
            h = self.with_x2c.xp.kron(self.with_x2c.xp.eye(2), h)
        return h

    def dip_moment(self, mol=None, dm=None, unit='Debye', verbose=lib.logger.NOTE,
                   picture_change=True, **kwargs):
        """Dipole moment -dE/dF of the relativistic energy (origin at zero)."""
        if mol is not None and mol is not self.mol:
            raise ValueError('dip_moment is available for the molecule of the SCF only')
        mol, helper = self.mol, self.with_x2c
        xp = helper.xp
        dm = xp.asarray(self.make_rdm1() if dm is None else dm)
        if picture_change:
            m = helper.operator(*helper.dipole_operator())
        else:
            with mol.with_common_orig((0, 0, 0)):
                m = xp.asarray(mol.intor_symmetric('int1e_r'))
        el = host(xp.einsum('xij,ji->x', m, _spin_sum(dm, mol.nao)).real)
        dip = mol.atom_charges() @ mol.atom_coords() - el
        debye = unit.upper() == 'DEBYE'
        dip = dip * nist.AU2DEBYE if debye else dip
        lib.logger.new_logger(mol, verbose).note(
            'Dipole moment(X, Y, Z, %s): %8.5f, %8.5f, %8.5f',
            'Debye' if debye else 'A.U.', *dip)
        return dip

    def Gradients(self):
        if self.istype('GHF'):
            raise NotImplementedError('no GHF gradient with a scalar Hamiltonian')
        if _is_gpu(self):
            from electrolites import x2c_grad
            return x2c_grad.Gradients(self)
        return super().Gradients()

    nuc_grad_method = Gradients

    def Hessian(self):
        raise NotImplementedError('no analytic Hessian with a scalar Hamiltonian')

    def sfx2c1e(self):
        raise ValueError('the mean field already has a scalar Hamiltonian')
    x2c = x2c1e = sfx2c = sfx2c1e

    def _convert(self, name):
        if (name == 'to_cpu') == (self.with_x2c.xp is np):
            return self
        if self.with_x2c.external is not None:
            raise NotImplementedError('convert before setting an external potential')
        bare = self.undo_x2c()
        if name == 'to_gpu':
            from pyscf.scf import uhf
            # GPU4PySCF provides restricted HF1e only. Preserve the two UHF
            # spin blocks, including the unoccupied beta space.
            if type(bare) is uhf.HF1e:
                bare = lib.view(bare, uhf.UHF)
        obj = getattr(bare, name)()
        settings = self.with_x2c.settings()
        converted = scalar_relativistic(obj, **settings)
        converted._scalar_reference = self._scalar_reference
        if (self.with_x2c.method == 'zora' and self.converged
                and self._zora_reference is self.with_x2c._zora_settings
                and settings == self._zora_reference):
            # Conversion changes the array backend only. Preserve the
            # settings used for these eigenpairs until the next reset.
            converted.converged = True
            converted.with_x2c._zora_settings = settings
            converted._zora_reference = settings
        return converted

    def to_gpu(self):
        return self._convert('to_gpu')

    def to_cpu(self):
        return self._convert('to_cpu')


class _ScalarGPUHF1e(_ScalarSCF):
    """Keep an HF1e solve on device if the generalized solver is unavailable."""

    def eig(self, fock, s, overwrite=False, x=None):
        from gpu4pyscf.lib import cusolver
        try:
            return super().eig(fock, s, overwrite=overwrite, x=x)
        except cusolver.LinAlgError:
            if x is not None or overwrite:
                raise
            # GPU4PySCF 1.8.1 HF1e skips the orthogonalizer that its usual
            # SCF kernel supplies. The standard Hermitian solve still works.
            return super().eig(fock, s, x=self.check_linear_dependency(s))


def scalar_relativistic(mf, method='dkh2', potential=None, one_centre=False,
                        light_speed=None, grid=ZORA_GRID):
    """Use a scalar-relativistic core Hamiltonian in a molecular HF/KS object.

    method : 'dkh2', 'dkh1', 'zora', 'x2c' (spin-free one-electron X2C), or 'nr'
        (nonrelativistic; gives GPU4PySCF finite nuclei).
    potential : ZORA only.  'model' (default) is the scheme of van Wuellen (1998): nuclei
        plus the Coulomb and LDA potential of superposed atomic densities, which are
        fitted here and are not ORCA's.  'sap' puts a superposition of atomic
        potentials in the denominator, 'nuclear' only the nuclei.
    one_centre : take the relativistic correction from atomic blocks with their own
        nucleus only.
    light_speed : default ``pyscf.lib.param.LIGHT_SPEED``.
    grid : ZORA only, (radial, angular) points per atom of the kinetic-energy quadrature.

    Finite nuclei follow ``mol.nucmod``.  Apply this function before
    ``density_fit``, solvent or QM/MM wrappers.
    """
    from pyscf.scf import dhf
    mol = getattr(mf, 'mol', None)
    if mol is None or not hasattr(mf, 'get_hcore') or not hasattr(mf, 'make_rdm1'):
        raise ValueError('expected a PySCF or GPU4PySCF HF/KS object')
    _check_mol(mol)
    if isinstance(mf, dhf.DHF) or getattr(mf, 'with_x2c', None) is not None:
        raise ValueError('the mean field already has a relativistic Hamiltonian')
    if 'get_hcore' in mf.__dict__ or getattr(mf, 'mm_mol', None) is not None:
        raise ValueError('apply scalar_relativistic before changing the core Hamiltonian')
    xp, mixin = np, _ScalarSCF
    if _is_gpu(mf):
        import cupy as xp
        from gpu4pyscf.scf.rohf import HF1e
        if isinstance(mf, HF1e):
            mixin = _ScalarGPUHF1e
    helper = ScalarHelper(mol, method, potential, one_centre, light_speed, grid, xp)
    return lib.set_class(mixin(mf, helper), (mixin, mf.__class__))


def scaled_zora(mf):
    """Post-SCF scaled ZORA orbital energies of a converged HF or KS reference.

    Return a dict of NumPy or CuPy arrays with the shape and ordering of
    ``mf.mo_energy``.  ``small_norm2`` is <i|Q|i>, ``scale`` is its energy
    factor 1/(1 + <i|Q|i>), ``unscaled`` holds the original eigenvalues and
    ``mo_energy`` the scaled ones in Eh.  No field of the mean field is changed.
    For ROHF/ROKS these are the effective canonical orbital energies. For a
    spinor, both spin components contribute to the same small-component norm.

    This is the scalar single-point prescription of van Lenthe, Ehlers and
    Baerends, JCP 110, 8943 (1999), Eqs. (5) and (6b). It does not provide
    a new total energy, density, gradient or correlated energy denominator.
    """
    helper = getattr(mf, 'with_x2c', None)
    if not isinstance(helper, ScalarHelper) or helper.method != 'zora':
        raise ValueError("scaled_zora needs a scalar_relativistic(mf, 'zora') reference")
    if (not mf.converged or helper._zora_settings is None
            or getattr(mf, '_zora_reference', None) is not helper._zora_settings
            or mf.mo_energy is None or mf.mo_coeff is None):
        raise ValueError('scaled_zora requires a converged SCF with orbital energies')
    if helper.mol is not mf.mol:
        raise ValueError('the ZORA helper and SCF reference use different molecules')
    xp, nao = helper.xp, mf.mol.nao

    def array(x):
        if isinstance(x, (list, tuple)):
            return xp.stack([xp.asarray(block) for block in x])
        return xp.asarray(x)

    e, coeff = array(mf.mo_energy), array(mf.mo_coeff)
    spinor = mf.istype('GHF')
    if (e.ndim not in (1, 2) or (e.ndim == 2 and (e.shape[0] != 2 or spinor))
            or coeff.shape != e.shape[:-1] + (nao * (2 if spinor else 1), e.shape[-1])):
        raise ValueError('incompatible orbital energies and coefficients for scaled ZORA')
    if not xp.isrealobj(e) or not xp.isfinite(e).all():
        raise ValueError('scaled ZORA needs finite real orbital energies')
    if spinor:
        coeff = coeff.reshape(2, nao, -1)

    def diagonal(op):
        v = xp.einsum('...pi,...pi->...i', coeff.conj(), op @ coeff).real
        return v.sum(axis=0) if spinor else v

    norm = diagonal(xp.asarray(mf.mol.intor_symmetric('int1e_ovlp')))
    if not xp.all(abs(norm - 1) < 1.e-7):
        raise ValueError('ZORA orbitals must be normalized in the AO overlap metric')
    q = diagonal(helper.zora_norm_matrix())
    if not xp.all(xp.isfinite(q) & (q >= 0)):
        raise ValueError('invalid ZORA small-component norm. Check grid and one-centre approximation')
    scale = 1 / (1 + q)
    return dict(mo_energy=e * scale, unscaled=e.copy(), small_norm2=q, scale=scale)


def contact_density(mf, atoms=None, dm=None, picture_change=True):
    """Electron density at the nuclei (a0^-3), the derivative of the energy.

    With a Gaussian nucleus the density is averaged over the normalised nuclear
    charge distribution: dE/d<r^2> = (2 pi/3) Z rho.
    """
    helper = getattr(mf, 'with_x2c', None)
    if not isinstance(helper, ScalarHelper):
        raise ValueError('contact_density needs a scalar_relativistic mean field')
    atoms = range(mf.mol.natm) if atoms is None else atoms
    dm = mf.make_rdm1() if dm is None else dm
    m = helper.field_gradient(dm, atoms, picture_change)
    return -np.trace(m, axis1=1, axis2=2) / (4 * np.pi)
