"""Twice-differentiated RHF and Boys stationarity for local correlation."""
from types import SimpleNamespace

import numpy as np
from pyscf import df, lo

from .orbital_response import _boys_solve, boys_response, rhf_response, validate_reference
from .response import _host


def _boys_second(mol, lmo, first, transport, r, dr, d2r):
    """Second derivative of sum_m <r_m>_ii <r_m>_ip, before LMO relaxation."""
    n = lmo.shape[1]
    if n < 2:
        return transport, dict(residual=0., nullity=0., null_rhs=0.)
    loc = lo.Boys(mol, lmo)
    g, hop, _ = loc.gen_g_hop(np.eye(n))

    def sym(t):
        return t + t.swapaxes(1, 2)

    z = lmo.T @ r @ lmo
    dz = sym(first.T @ r @ lmo) + lmo.T @ dr @ lmo
    d2z = sym(transport.T @ r @ lmo + 2*first.T @ dr @ lmo) + (
        2*first.T @ r @ first + lmo.T @ d2r @ lmo)

    def product(a, b):
        return np.einsum('xii,xip->pi', a, b)

    rhs = product(d2z, z) + 2*product(dz, dz) + product(z, d2z)
    return _boys_solve(loc, g, hop, lmo, transport, rhs, 1.e-9)


class Orbitals:
    """Common data at the expansion point. Retain canonical frozen-core motion."""

    def __init__(self, base):
        self.mf = mf = validate_reference(base)
        self.s = np.asarray(mf.get_ovlp())
        self.f = np.asarray(mf.get_fock())
        self.c = np.asarray(mf.mo_coeff)
        occ = np.asarray(mf.mo_occ)
        n = int(np.count_nonzero(occ))
        if n == 0 or not np.all(occ[:n] == 2) or n >= self.c.shape[1]:
            raise ValueError('need occupied orbitals followed by virtual orbitals')
        self.nc = nc = base.orb.ncore
        self.co = self.c[:, :n]
        self.e = np.asarray(mf.mo_energy[:n])
        if np.max(abs(self.c.T @ self.f @ self.c - np.diag(mf.mo_energy))) > 1.e-7:
            raise ValueError('RHF orbitals must be canonical at the reference')
        if np.min(mf.mo_energy[n:]) - self.e.max() < 1.e-8:
            raise ValueError('occupied and virtual orbitals must be separated')
        if nc and np.min(abs(self.e[:nc, None] - self.e[None, nc:])) < 1.e-8:
            raise ValueError('the frozen core splits a degenerate occupied block')
        self.l = _host(base.orb.C_lmo)
        self.rotation = self.co[:, nc:].T @ self.s @ self.l
        if not np.allclose(self.co[:, nc:] @ self.rotation, self.l, atol=1.e-8, rtol=0.):
            raise ValueError('LMOs do not span the active occupied space')
        with mf.mol.with_common_orig((0., 0., 0.)):
            self.r = mf.mol.intor('int1e_r', comp=3)
        self.int3c = df.incore.aux_e2(mf.mol, base.auxmol, 'int3c2e')
        self.metric = base.auxmol.intor('int2c2e')

    def field(self, v):
        mf, s, c = self.mf, self.s, self.co
        zero = np.zeros_like(s)
        dc, df1, error = rhf_response(mf, zero, v)
        d2c, df2, info = self.curvature(dc, df1, zero, zero, zero)
        dr = np.zeros_like(self.r)
        dl, d2l = self.localize(dc, d2c, dr, dr, info)
        info['cphf_residual'] = error
        direction = SimpleNamespace(ds=0., df=(df1, df2), dc=(dc, d2c), dl=(dl, d2l),
                                    dr=0., db=0., dm=0.)
        dm = 2*(dc @ c.T + c @ dc.T)
        return direction, float(np.sum(dm*v)), info

    def occupied_derivative(self, dc, df1, ds):
        """Occupied Lagrange multiplier, including repeated eigenvalues."""
        c, s, e = self.co, self.s, self.e
        u = c.T @ s @ dc
        return c.T @ (df1 @ c - ds @ c*e) + (e[:, None]-e)*u

    def curvature(self, dc, df1, ds, d2s, explicit):
        """Reuse the linear CPHF operator with second-order source terms.

        explicit includes integral derivatives and their products with
        the first density response. The induced potential from C'' stays
        on the left of the CPHF equation.
        """
        mf, s, c, e = self.mf, self.s, self.co, self.e
        sc = s @ c
        de = self.occupied_derivative(dc, df1, ds)
        source = explicit + np.asarray(mf.get_veff(mf.mol, 4*dc @ dc.T))
        # Twice differentiated C.T S C = I fixes the occupied metric.
        a = dc.T @ ds @ c
        extra = 2*sc @ (dc.T @ s @ dc + a + a.T) @ sc.T
        s_eff = d2s + extra
        # Match (F_eff C - S_eff C e) to the differentiated eigenproblem.
        b = 2*(df1 @ dc - ds @ dc*e - (s @ dc + ds @ c) @ de) + extra @ c*e
        f_eff = source + b @ sc.T
        d2c, _, error = rhf_response(mf, s_eff, f_eff)
        df2 = source + np.asarray(mf.get_veff(mf.mol, 2*(d2c @ c.T+c @ d2c.T)))
        metric = sc.T @ d2c
        norm = float(np.max(abs(metric+metric.T+c.T @ s_eff @ c)))
        if norm > 1.e-7:
            raise RuntimeError(f'RHF second response violates orthonormality by {norm:.3e}')
        return d2c, df2, dict(cphf_second_residual=error, metric_residual=norm)

    def localize(self, dc, d2c, dr, d2r, diagnostics):
        # C_active(t) R exp(t K + t² K2/2). First recover K, then
        # determine K2 from the same localization Hessian.
        q = dc[:, self.nc:] @ self.rotation
        dl, b1 = boys_response(self.mf.mol, self.l, q, self.r, dr)
        k = self.l.T @ self.s @ (dl-q)
        q2 = d2c[:, self.nc:] @ self.rotation + 2*q @ k + self.l @ k @ k
        d2l, b2 = _boys_second(self.mf.mol, self.l, dl, q2, self.r, dr, d2r)
        if b1['nullity'] or b2['nullity']:
            raise ValueError('Boys Hessian has a null mode, local second response is ambiguous')
        diagnostics.update(boys=b1, boys_second=b2)
        return dl, d2l
