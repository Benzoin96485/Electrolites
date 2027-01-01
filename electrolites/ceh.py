"""Molecular CEH-v2 charges and analytic Cartesian response for DRACO.

The Hamiltonian and atom parameters follow tblite 0.8.0 and Müller
et al. (doi:10.1021/acs.jpca.4c06989). See docs/M6_DRACO_NATIVE_CEH.md.
"""
from functools import lru_cache

import numpy as np
from pyscf import gto
from pyscf.data.elements import ELEMENTS
from scipy.linalg import eigh
from scipy.special import erfc, expit

from . import _ceh_data, _eeq
from ._draco_external import _ceh_state

_KT = 4000.*3.166808578545117e-6


def _fermi(e, count):
    """Fermi occupations at a fixed number of electrons of one spin."""
    if count == 0 or count == len(e):
        return np.full_like(e, float(count != 0))
    lo, hi = e[0]-50*_KT, e[-1]+50*_KT
    for _ in range(60):
        mu = (lo+hi)*.5
        z = (mu-e)/_KT
        # Balance particle and hole counts even across a large gap.
        if expit(z[count:]).sum() > expit(-z[:count]).sum():
            hi = mu
        else:
            lo = mu
    return expit(z)


# Orthonormal symmetric traceless tensors in libcint's real d order.
_D = np.array([[[0, 1, 0], [1, 0, 0], [0, 0, 0]],
               [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
               np.diag([-1., -1., 2.])/np.sqrt(3.),
               [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
               np.diag([1., -1., 0.])])/np.sqrt(2.)


def _operator(size, n, coeff):
    """Bond-axis sigma/pi/delta scaling without local frame rotations."""
    sigma, pi, delta = coeff
    op = np.eye(size)*sigma
    if size >= 4:
        op[1:4, 1:4] = np.eye(3)*pi+(sigma-pi)*np.outer(n, n)
    if size == 9:
        b = _D@n
        a = b@n
        axial = 1.5*np.outer(a, a)
        transverse = 2*(b@b.T-np.outer(a, a))
        op[4:, 4:] = delta*np.eye(5)+(sigma-delta)*axial+(pi-delta)*transverse
    return op


def _mean(a):
    return .5*(a[:, None]+a)


class _Model:
    def __init__(self, z, x, charge, spin):
        if np.max(z) > 86:
            raise ValueError('native CEH supports elements 1 to 86')
        charge, spin = _ceh_state(z, charge, spin)
        table = _ceh_data.parameters()
        ids = z-1
        symbols = [ELEMENTS[i] for i in z]
        basis = {ELEMENTS[i]: _ceh_data.basis(i, table) for i in np.unique(z)}
        self.mol = gto.M(atom=list(zip(symbols, x-x.mean(axis=0))), unit='Bohr',
                         basis=basis, charge=charge, spin=spin, verbose=0)
        self.s = self.mol.intor_symmetric('int1e_ovlp')
        starts = self.mol.aoslice_by_atom()[:, 2:]
        self.slices = [slice(i, j) for i, j in starts]
        widths = starts[:, 1]-starts[:, 0]
        a = self.atom = np.repeat(np.arange(len(z)), widths)
        l = self.mol._bas[:, gto.ANG_OF]
        l = np.repeat(l, 2*l+1)
        self.d, r = _eeq._pairs(x)
        self.r = r
        self.pairs = []
        self.scaled = self.s.copy()
        coeff = table['p_ceh_h0k'][ids]
        for i, j in zip(*np.tril_indices(len(z), -1)):
            if widths[i] > widths[j]:
                i, j = j, i
            row, col = self.slices[i], self.slices[j]
            pair = np.sqrt(coeff[i]*coeff[j])
            direction = self.d[i, j]/r[i, j]
            op = _operator(row.stop-row.start, direction, pair)
            self.pairs.append((i, j, pair, direction, op))
            self.scaled[row, col] = op@self.s[row, col]
            self.scaled[col, row] = self.scaled[row, col].T
        self.k = _mean(table['kll'][l])
        self.k[a[:, None] == a] = 1.

        def vector(name):
            return table[name][ids, 0]

        self.rc = 2*_mean(vector('ceh_cov_radii'))
        en = vector('pauling_en_ceh')
        self.den = en-en[:, None]
        cn = self._coord(3.15).sum(1)
        cen = (self._coord(2.65)*self.den).sum(1)
        self.kcn = table['p_ceh_kcn'][ids[a], l]
        self.ken = table['p_ceh_kcn_en'][ids[a], l]
        self.levels = table['p_ceh_selfenergy'][ids[a], l]+self.kcn*cn[a]+self.ken*cen[a]
        self.formal = vector('p_ceh_en_to_q')
        self.q0 = self.formal*cen+.2*charge/len(z)
        gam = _mean(vector('p_ceh_hubbard'))
        self.kernel = gam/(1+gam*(r-np.eye(len(z))))
        self.third = vector('p_ceh_hubbard_derivs')
        self.v = self.kernel@self.q0+self.third*self.q0**2
        self.h = _mean(self.levels)*self.k*self.scaled - _mean(self.v[a])*self.s
        self.e, self.c = eigh(self.h, self.s)
        ref = table['reference_occ'][ids].sum(1)
        ne = round(sum(ref))-charge
        self.f = np.array([_fermi(self.e, (ne+u)//2) for u in (spin, -spin)])
        self.p = (self.c*self.f.sum(0))@self.c.T
        self.q = ref-np.bincount(a, weights=(self.p*self.s).sum(1))

    def _coord(self, k):
        out = .5*erfc(k*(self.r/self.rc-1))
        out[self.r > 25.] = 0.
        np.fill_diagonal(out, 0.)
        return out

    def _slope(self, k):
        b = k/self.rc
        slope = -b*np.exp(-(b*(self.r-self.rc))**2)/np.sqrt(np.pi)
        slope[self.r > 25.] = 0.
        np.fill_diagonal(slope, 0.)
        return slope

    def _density_adjoint(self, bar):
        # P S is a matrix function of S^-1 H. In the unperturbed
        # generalized eigenbasis, d(S^-1 H) = C^T (dH C - dS C e).
        weights = -self.c.T@((bar[self.atom, None])*self.s)@self.c
        # The population operator in this frame is C^-1 diag(bar) C.
        # Its transpose is used for the Frobenius contraction above.
        w = np.zeros_like(self.s)
        for f in self.f:
            derivative = -f*(1-f)/_KT
            term = weights*_loewner(self.e, f, derivative)
            if derivative.sum():
                # The Fermi level moves to keep this spin's count fixed.
                term[np.diag_indices(len(self.e))] -= derivative*(term.trace()/derivative.sum())
            w += term
        bh = self.c@w@self.c.T
        bs = -self.c@(w*self.e)@self.c.T
        return .5*(bh+bh.T), .5*(bs+bs.T)

    def _overlap_gradient(self):
        # The independent displacement for each AO pair moves the
        # first centre. Translation invariance supplies the other sign.
        ds = -self.mol.intor('int1e_ipovlp', comp=3)
        ds[:, self.atom[:, None] == self.atom] = 0.
        dt = np.zeros_like(ds)
        for i, j, pair, n, op in self.pairs:
            row, col = self.slices[i], self.slices[j]
            dop = _operator_gradient(len(op), n, pair, self.r[i, j])
            block = op@ds[:, row, col]+dop@self.s[row, col]
            dt[:, row, col] = block
            dt[:, col, row] = -block.swapaxes(-1, -2)
        return ds, dt

    def gradient(self, bar, ds, dt):
        """Derivative of bar @ charges, with one spectral adjoint."""
        bh, bs = self._density_adjoint(bar)
        a = self.atom
        # Reverse the CN shifts and effective-charge potential.
        levels = (bh*self.k*self.scaled).sum(1)
        v = -np.bincount(a, weights=(bh*self.s).sum(1))
        bcn = np.bincount(a, weights=levels*self.kcn)
        ben = np.bincount(a, weights=levels*self.ken)
        ben += self.formal*(self.kernel@v+2*self.third*self.q0*v)
        pair = (bcn[:, None]*self._slope(3.15)+ben[:, None]*self.den*self._slope(2.65)
                -v[:, None]*self.kernel**2*self.q0)
        out = _eeq._pull(self.d, self.r, pair)
        # Metric and potential terms use unscaled S. The hopping
        # term uses its bond-axis scaled counterpart.
        bs -= bh*_mean(self.v[a])
        bt = bh*self.k*_mean(self.levels)
        atomic = (bs*ds+bt*dt).sum(axis=-1).T
        np.add.at(out, a, 2*atomic)
        return out


def _loewner(e, f, derivative):
    """First divided difference, including repeated eigenvalues."""
    gap = e[:, None]-e
    # The direct occupation difference loses digits twice when a
    # nearly degenerate pair enters a second divided difference.
    particle_hole = f[:, None]*(1-f)
    numerator = -(particle_hole+particle_hole.T)*np.tanh(gap/(2*_KT))
    return np.divide(numerator, gap, out=_mean(derivative), where=gap != 0.)


def _operator_gradient(size, n, coeff, r):
    sigma, pi, delta = coeff
    dn = (np.eye(3)-np.outer(n, n))/r
    out = np.zeros((3, size, size))
    if size >= 4:
        u = dn[:, :, None]*n
        out[:, 1:4, 1:4] = (sigma-pi)*(u+u.swapaxes(1, 2))
    if size == 9:
        b = _D@n
        db = np.einsum('aij,xj->xai', _D, dn)
        a = b@n
        cross = 2*(dn@b.T)[:, :, None]*a
        aa = cross+cross.swapaxes(1, 2)
        bb = db@b.T+b@db.swapaxes(1, 2)
        out[:, 4:, 4:] = 1.5*(sigma-delta)*aa+2*(pi-delta)*(bb-aa)
    return out


def charges(z, x, charge=0, *, spin=0):
    """Return CEH-v2 charges and a pullback for Cartesian derivatives.

    Supply elemental atomic numbers, coordinates in bohr, total charge
    and signed spin imbalance. The temperature is fixed at 4000 K.
    The returned callable maps one weight per atom to an (N, 3)
    gradient and needs no displaced electronic calculations.
    """
    z, x = _eeq.geometry(z, x)
    model = _Model(z, x, charge, spin)

    @lru_cache(maxsize=1)
    def gradients():
        return model._overlap_gradient()

    def pullback(bar):
        bar = np.asarray(bar, dtype=float)
        if bar.shape != z.shape or not np.isfinite(bar).all():
            raise ValueError('expected one finite CEH charge derivative per atom')
        return model.gradient(bar, *gradients())

    return model.q.copy(), pullback


def derivatives(z, x, charge=0, *, spin=0):
    """Return charges, Jacobians and Hessians with flattened Cartesian axes.

    The three arrays have shapes (N,), (N, 3*N), and (N, 3*N, 3*N).
    Use charges() for a gradient-only pullback at lower cost.
    """
    from . import _ceh_response
    z, x = _eeq.geometry(z, x)
    return _ceh_response.derivatives(_Model(z, x, charge, spin))
