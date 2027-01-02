"""Directional second response of the closed-shell local MP2 functional."""
from types import SimpleNamespace, MethodType

import numpy as np

from . import setup as su
from .dual import array_module, eigenvalue_tolerance
from ._second import Jet, Numpy, einsum, solve
from .reference_cpu import rebind
from .ref_rhf import RefDLPNO, _screen_pairs
from .response import ResponseDLPNO, _host


def _energies(w, f):
    """Canonical eigenvalues for the primal step, full virtual block for response."""
    xp = array_module(f)
    e = Jet(w)
    e.frame = Jet(xp.diag(w), f.d, f.h)
    return e


def _orthocanonicalize(s, f, cut):
    # Match the reference pivots. Within this fixed span the metric at
    # the expansion point is I, so its inverse square root has derivatives
    # -M'/2 and 3 M'^2/4 - M''/2, including for repeated eigenvalues.
    xp = array_module(s)
    z, w = su.orthocanonicalize(_host(s.v), _host(f.v), cut)
    z = xp.asarray(z)
    m1, m2 = z.T @ s.d @ z, z.T @ s.h @ z
    x = Jet(z, -.5*z @ m1, z @ (.75*m1 @ m1 - .5*m2))
    return x, _energies(xp.asarray(w), x.T @ f @ x)


def _canonicalize(x, f):
    xp = array_module(x)
    p = x.T @ f @ x
    w, u = xp.linalg.eigh(p.v)
    return u, _energies(w, u.T @ p @ u)


def _natural_spectrum(density, linalg):
    w, u = array_module(density).linalg.eigh(density.v)
    return w[::-1], u[:, ::-1]


def _retained_space(density, w, u, n):
    """Orthonormal frame with no first-order motion within either subspace."""
    xp = array_module(density)
    a, b = u[:, :n], u[:, n:]
    if not b.shape[1]:
        return Jet(a)
    gap = w[None, :n] - w[n:, None]
    if float(xp.min(abs(gap))) <= eigenvalue_tolerance(w):
        raise ValueError('PNO selection splits a degenerate eigenvalue block')
    # Differentiate D A = A (A.T D A) in the discarded block, then use
    # A.T A = I to fix the symmetric part of the second derivative.
    m = density.d @ a
    k = (b.T @ m)/gap
    da = b @ k
    h = (b.T @ (density.h @ a + 2*density.d @ da) - 2*k @ (a.T @ m))/gap
    return Jet(a, da, b @ h - a @ (k.T @ k))


def _pair_solve(k, shift, ei, ej):
    """Solve F_i T + T F_j - shift T = -K in a fixed canonical frame."""
    left, right = ei.frame, ej.frame
    den = shift.v - ei.v[:, None] - ej.v[None, :]
    v = k.v/den

    def action(x):
        return left.d @ x + x @ right.d - shift.d*x

    d = (k.d + action(v))/den
    h = (k.h + left.h @ v + v @ right.h - shift.h*v + 2*action(d))/den
    return Jet(v, d, h)


def _dipole_contraction(dip, ei, ej, shift):
    return -(dip * _pair_solve(dip, shift, ei, ej)).sum()


_setup = SimpleNamespace(orthocanonicalize=_orthocanonicalize, canonicalize=_canonicalize)


class SecondMP2(ResponseDLPNO):
    """Differentiate the selected pair and PNO spaces of a converged energy."""

    _response_replay = True
    setup = rebind(ResponseDLPNO.setup, einsum=einsum)
    _dipole_energy = rebind(ResponseDLPNO._dipole_energy, einsum=einsum,
                            orthocanonicalize=_orthocanonicalize, _dipole_contraction=_dipole_contraction)

    def __init__(self, base, orbital, direction, backend):
        super().__init__(base, orbital, direction, level='mp2', backend=backend)
        # At a disabled cutoff an exactly zero coupling can still have
        # nonzero derivatives. Include it in the residual from the outset.
        if self.opt['F_CUT'] == 0:
            self.opt['F_CUT'] = -1.
        # The CuPy first-response constructor installs its own bound
        # methods on the instance. Use the second-order PAO frame below.
        self.__dict__.pop('_K_pao', None)
        self.numeric = Numpy(self.xp)
        names = dict(np=self.numeric, su=_setup, _natural_spectrum=_natural_spectrum,
                     _retained_space=_retained_space, _fock=lambda e: e.frame)
        for name in ('_sc_mp2_pair_energy', '_lmp2_pno_pair', 'sc_mp2_pair_energies',
                     'lmp2_pnos', '_store_pair', 'S'):
            setattr(self, name, MethodType(rebind(getattr(RefDLPNO, name), **names), self))

    def _dual(self, value, derivative=0.):
        d, h = derivative if isinstance(derivative, tuple) else (derivative, 0.)
        return Jet(self.xp.asarray(value), self.xp.asarray(d), self.xp.asarray(h))

    def _K_pao(self, p):
        # The selected PAOs can be almost linearly dependent. Contract
        # them into the orthonormal frame *before* forming quadratic
        # products to avoid cancellation in their second derivatives.
        i, j = self.pl.pairs[p]
        dom, aux, orb = self.pao[p], self.ribfs[p], self.orb
        ix = np.ix_(dom, dom)
        z, _ = su.orthocanonicalize(_host(orb.S_pao.v[ix]), _host(orb.F_pao.v[ix]), self.opt['S_CUT'])
        z = self.xp.asarray(z)
        b = orb.C_pao[:, dom] @ z
        m = b.T @ orb.S @ b
        norm = Jet(self.xp.eye(len(m)), -.5*m.d, .75*m.d @ m.d - .5*m.h)
        w = b @ norm
        f = w.T @ orb.F @ w
        eps, u = self.xp.linalg.eigh(f.v)
        e = _energies(eps, u.T @ f @ u)
        x = z @ (norm @ u)
        a = self.qia[np.ix_(aux, [i], dom)][:, 0] @ x
        b = self.qia[np.ix_(aux, [j], dom)][:, 0] @ x
        k = solve(self.J2c[np.ix_(aux, aux)], a).T @ b
        shift = orb.F_lmo[i, i] + orb.F_lmo[j, j]
        return x, e, k, _pair_solve(k, shift, e, e)

    def _mp2_residual(self):
        r, _ = super()._mp2_residual()
        for p, (e, t) in enumerate(zip(self.e_pno, self.T)):
            # The diagonal energies in the primal residual are constants.
            delta = e.frame - self.xp.diag(e.v)
            r[p] += delta @ t + t @ delta
        return r, None

    def lmp2_iterations(self):
        return super().lmp2_iterations(second=self.fragment_curvatures is not None)

    def kernel(self, *, resolve_pairs=False):
        self.fragment_curvatures = {} if resolve_pairs else None
        if self.fragment_plan is not None:
            from .fragment_response import replay
            self.e_pno = []
            replay(self)
        else:
            self.setup()
            _screen_pairs(self, None)
            self.lmp2_pnos()
            if self.opt['LMP2_MODE'] == 'semicanonical':
                self.e_lmp2 = sum((k*(2*t-t.T)).sum() for k, t in zip(self.K, self.T))
            else:
                self.lmp2_iterations()
        if len(self.pl) and not resolve_pairs and self.opt['LMP2_MODE'] != 'semicanonical':
            # Hylleraas functional E + sum (2T - T.T) : R. The pair
            # Jacobian is self-adjoint over the full ordered pair list.
            # At R=0 this is stationary in T. Only the first response
            # of the amplitudes enters the curvature.
            residual, _ = self._mp2_residual()
            correction = sum((r*(2*t-t.T)).sum() for r, t in zip(residual, self.T))
            self.e_lmp2.h += correction.h
        return dict(lmp2_iter=self.e_lmp2, pno_trunc=self.de_pno_total, dipole=self.de_dipole,
                    sc_lmp2=self.de_lmp2_eliminated)
