"""One-electron nuclear magnetic dipole operators for scalar_rel HF and KS.

Spin and nucleus-orbit integrals are in bohr**-3, without coupling
constants. See docs/M6_MAGNETIC_PC.md for conventions and derivations.
"""
from numbers import Real

import numpy as np
from pyscf import gto
from scipy.special import gammainc

from electrolites._population import host
from electrolites.scalar_rel import (ScalarHelper, _X2CProjection, _zora_factor,
                                     _zora_grids)

__all__ = ['magnetic_operators']


def _zeta(mol, atom, magnetization):
    if magnetization == 'charge':
        return float(mol._env[mol._atm[atom, gto.PTR_ZETA]])
    if magnetization == 'point':
        return 0.
    if (isinstance(magnetization, Real) and not isinstance(magnetization, bool)
            and np.isfinite(magnetization) and magnetization > 0):
        return float(magnetization)
    raise ValueError("magnetization must be 'charge', 'point' or a positive "
                     "Gaussian exponent in bohr**-2")


def _field_derivative(mol, atom, zeta):
    """<i|F_u d_v|j>, F = -grad_r G. Integrate d_u by parts only once."""
    n = mol.nao
    with mol.with_rinv_origin(mol.atom_coord(atom)), mol.with_rinv_zeta(zeta):
        ab = mol.intor('int1e_iprinvip', comp=9)
        aa = mol.intor('int1e_ipiprinv', comp=9)
    ab += aa.swapaxes(1, 2)
    return ab.reshape(3, 3, n, n)


def _adj(m):
    return m.conj().swapaxes(-1, -2)


class _DKH:
    """Free-particle blocks shared by magnetic and spin-orbit derivatives."""

    def __init__(self, tr, order):
        xp, self.c = tr.xp, tr.c
        self.order = order
        self.p = xp.sqrt(2 * tr.t)
        e = self.c * xp.sqrt(self.p**2 + self.c**2)
        self.a = xp.sqrt(.5 + .5 * self.c**2 / e)
        self.b = self.a * self.c / (e + self.c**2)
        if order == 2:
            self.gap = e[:, None] + e
            self.ov = (self.b[:, None] * tr.w * (self.a / self.p)
                       - self.a[:, None] * tr.v * (self.p * self.b))

    def pair(self, u, v):
        """Mixed derivative of the Hermitian DKH2 virtual-pair sum."""
        h = .5 * ((u / self.gap) @ _adj(v) + (v / self.gap) @ _adj(u))
        return h + _adj(h)

    def odd(self, m):
        # m is the UL coefficient in units of mu_B. The lower basis is
        # sigma.p / |p|, hence D'_LS = 2c m / |p| in these units.
        ma = m * (2 * self.c / self.p)
        pb = self.p * self.b
        return self.a[:, None] * ma * self.a - pb[:, None] * _adj(ma) * pb

    def __call__(self, m):
        h = self.a[:, None] * m * (2 * self.c * self.b)
        h = h + _adj(h)
        if self.order == 2:
            h += self.pair(self.ov, self.odd(m))
        return h


def _x2c(tr, order):
    xp, c = tr.xp, tr.c
    p = xp.sqrt(2 * tr.t)
    ss = tr.w / p[:, None] / p - xp.eye(len(p)) * (2 * c**2)
    dec = _X2CProjection(xp, tr.v, xp.diag(c * p), ss)

    def project(m):
        ls = m * (2 * c / p)
        if order == 1:
            h = dec.r.T @ ls @ (dec.x @ dec.r)
            return h + _adj(h)
        return dec.project(ls=ls).d

    return project


def _zora_delta(helper, mol, atom, zeta):
    """<i|(K - 1) F_u d_v|j> in the SCF quadrature, K=2c²/(2c²-V)."""
    xp = helper.xp
    grids = _zora_grids(mol, helper.grid)
    grids.build(with_non0tab=False)
    n = mol.nao
    out = xp.zeros((3, 3, n, n))
    block = max(256, int(1.6e8 / (8 * 5 * n)))
    for start in range(0, len(grids.weights), block):
        w = grids.weights[start:start + block]
        xyz = grids.coords[start:start + block][w != 0]
        d = xyz - mol.atom_coord(atom)
        r = np.linalg.norm(d, axis=1)
        if (r == 0).any():
            raise ValueError('a nonzero-weight ZORA grid point coincides with the nucleus')
        k1 = 2 * _zora_factor(mol, xyz, range(mol.natm), helper.potential,
                              helper.light_speed)
        weight = k1 * w[w != 0] / r**3
        if zeta:
            weight *= gammainc(1.5, zeta * r**2)
        name = 'GTOval_cart_deriv1' if mol.cart else 'GTOval_sph_deriv1'
        ao = xp.asarray(mol.eval_gto(name, xyz))
        for u, field in enumerate(xp.asarray(d.T * weight)):
            out[u] += (ao[0] * field[:, None]).T @ ao[1:]
    return out


def _picture_order(helper, picture_change):
    """Check the order without constructing magnetic transformation matrices."""
    if not isinstance(helper, ScalarHelper):
        raise TypeError('expected a scalar_rel.ScalarHelper')
    method = helper.method
    maximum = {'nr': 0, 'dkh1': 1, 'dkh2': 2, 'x2c': 2, 'zora': 1}[method]
    order = maximum if picture_change is None else picture_change
    if (not isinstance(order, (int, np.integer)) or isinstance(order, bool)
            or not 0 <= order <= maximum):
        raise ValueError(f'picture_change for {method} must be an integer in [0,{maximum}]')
    if order and helper.one_centre and helper.mol.natm > 1:
        raise NotImplementedError('molecular one-centre magnetic picture change')
    return int(order)


class _Magnetic:
    """Build one decoupling and reuse it for all sites of a density."""

    def __init__(self, helper, picture_change):
        order = _picture_order(helper, picture_change)
        method = helper.method
        self.helper, self.order, self.xp = helper, order, helper.xp
        self.project = None
        if not order or method == 'zora':
            # These two operators are local, so work in the contracted basis.
            self.mol, self.contr = helper.mol, None
            if not order:
                return
            helper._build()  # includes a kinetic-energy grid check
            if helper.settings() != helper._zora_settings:
                raise ValueError('ZORA settings changed since building the Hamiltonian')
        else:
            self.mol, self.contr, parts, _ = helper._build()
            tr = parts[0][1] if helper.one_centre else parts
            if tr.method != method or helper.light_speed != tr.c:
                raise ValueError('scalar settings changed since building the Hamiltonian')
            self.project = (_x2c if method == 'x2c' else _DKH)(tr, order)
            self.b, self.back = tr.b, tr.binv @ self.contr

    def _transform(self, m):
        if self.project is None:
            return m + _adj(m)
        a = self.project(self.b.T @ m @ self.b)
        return self.back.T @ a @ self.back

    def _field(self, atom, magnetization, spin_dm):
        if not (isinstance(atom, (int, np.integer)) and 0 <= atom < self.mol.natm
                and self.mol.atom_charge(atom) > 0):
            raise ValueError('expected the index of a real nucleus')
        xp, rho = self.xp, None
        zeta = _zeta(self.mol, atom, magnetization)
        f = xp.asarray(_field_derivative(self.mol, atom, zeta))
        trace = f[0, 0] + f[1, 1] + f[2, 2]
        if spin_dm is not None:
            # Report a bare density, never infer one from a relativistic A_iso.
            tr = trace if self.contr is None else self.contr.T @ trace @ self.contr
            rho = -xp.einsum('ij,ji', tr + tr.T, spin_dm) / (4 * np.pi)
        if self.order and self.helper.method == 'zora':
            f += _zora_delta(self.helper, self.mol, atom, zeta)
            trace = f[0, 0] + f[1, 1] + f[2, 2]
        for u in range(3):
            f[u, u] -= trace
        return f, rho, zeta

    def _noc(self, f):
        # F x p in the nonrelativistic limit. The factor 1/2 removes the
        # doubling from the two off-diagonal blocks for the NOC convention.
        return -.5j * self.xp.stack([f[i, j] - f[j, i] for i, j in ((1, 2), (2, 0), (0, 1))])

    def site(self, atom, magnetization, *, spin_dm=None):
        xp, n = self.xp, self.helper.mol.nao
        f, rho, zeta = self._field(atom, magnetization, spin_dm)
        spin = self._transform(f.reshape(9, self.mol.nao, self.mol.nao))
        if spin_dm is not None:
            a = xp.einsum('kij,ji->k', spin, spin_dm)
            return host(a).reshape(3, 3), float(rho), zeta
        return spin.reshape(3, 3, n, n), self._transform(self._noc(f))


def magnetic_operators(helper, atom, *, picture_change=None, magnetization='charge'):
    """Return spin and nucleus-orbit operators on the helper's array backend.

    Use the ScalarHelper attached as mf.with_x2c by scalar_relativistic.
    The (3,3,nao,nao) real spin tensor is ordered (electron, nuclear, bra,
    ket). Its nonrelativistic limit is the FC+SD integral. The imaginary
    Hermitian (3,nao,nao) operator tends to L_N / r_N**3. Both have units
    bohr**-3. No magnetons, g factors, SOC or spin response are included.

    picture_change defaults to the full order for the Hamiltonian. Zero
    gives bare operators, 1 selects DKH1, fixed X2C or ZORA, 2 selects DKH2
    or the full spin-free X2C derivative. The default nuclear magnetization
    follows the charge model. Use 'point' or a positive Gaussian exponent
    in bohr**-2 to change the magnetization alone.
    """
    return _Magnetic(helper, picture_change).site(atom, magnetization)
