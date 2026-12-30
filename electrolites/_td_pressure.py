"""The pressure Hessian acting on a transition and its total density derivative."""
import numpy as np

from ._population import array_module, host
from .pressure import AREA_WINDOW, GPA, TRACE_WINDOW, _reciprocal, _step


class Field:
    """Charge response shared by the transition and orbital-adjoint equations.

    The physical transition q is 2 V (X+Y).T O.T for a restricted singlet,
    zero for a restricted triplet and the sum of both spin blocks for UHF.
    Only its symmetric part couples to the scalar pressure potential.
    """

    def __init__(self, model, ground, pcm=None):
        self.model, self.pcm = model, pcm
        self.surface = model.surface
        self.xp, self.dm = model._total(ground)
        self._traces = None

    @property
    def traces(self):
        if self._traces is None:
            m = self.model
            g, f = m._moments(self.dm[None])[:, 0]
            r, r1, r2, r3 = _reciprocal(f, m.suppress_negative, third=True)
            self._traces = (g, f, r, r1, r2, r3)
        return self._traces

    def response(self, dm, *, transition=False):
        """Apply the scalar density kernel, with an optional C-PCM reaction field."""
        xp = self.xp
        m = self.model
        if m.gostshyp:
            g, _, _, r1, r2, _ = self.traces
            dg, df = m._moments(dm.reshape(-1, *dm.shape[-2:]))
            a = m._matrix(xp, m._weight*r1*df, m._weight*(r1*dg+g*r2*df))
            a = a.reshape(dm.shape)
        else:
            a = xp.zeros_like(dm)
        if self.pcm is not None:
            a += self.pcm.response(dm, transition=transition)
        return a

    def third(self, q):
        """Derivative of E''[q,q] with q held fixed, in AO matrix form."""
        m = self.model
        if not m.gostshyp:
            return None
        g, _, _, _, r2, r3 = self.traces
        u, v = m._moments(q[None])[:, 0]
        dg = m._weight*r2*v*v
        df = m._weight*(2*r2*u*v+g*r3*v*v)
        return m._matrix(self.xp, dg[None], df[None])[0]

    def explicit(self, z, q, *, gradient=True):
        """Pressure and geometry derivatives of E + F:Z + E''[Q,Q] at fixed AO matrices."""
        m = self.model
        g, f, r, r1, r2, r3 = self.traces
        xp = array_module(z)
        (a, u), (b, v) = m._moments(xp.stack((z, q)))
        area = m.surface['area'][m._active]
        w = GPA*area*_step(area, *AREA_WINDOW)[0]
        # Work per GPa, including the right derivative at zero pressure.
        ground = g*r
        difference = a*r+g*r1*b
        transition = 2*u*v*r1+g*r2*v*v
        terms = np.array([ground, difference, transition]) @ w
        if not np.all(np.isfinite(terms)):
            raise RuntimeError('nonfinite GOSTSHYP pressure derivative')
        details = dict(pv=m.pv, gostshyp=m.gostshyp, surface=m.surface_discretization_method,
                       points=len(f), suppress_negative=m.suppress_negative,
                       negative=int((f < 0.).sum()), regularized=int((abs(f) < TRACE_WINDOW[1]).sum()),
                       d_pv=GPA*m.volume(), d_gostshyp=float(terms.sum()),
                       d_ground=float(terms[0]), d_difference=float(terms[1]),
                       d_transition=float(terms[2]), d_excitation=float(terms[1:].sum()),
                       coupling=float(m.gostshyp*terms[2]))
        if gradient:
            pv = m.pv*GPA*m.surface.volume_gradient()
            grad = np.zeros_like(pv)
            if m.gostshyp:
                eg = m._weight*np.stack((r+r1*b+r2*v*v, r, 2*r1*v))
                ef = m._weight*np.stack((g*r1+a*r1+g*r2*b+2*u*v*r2+g*r3*v*v,
                                         g*r1, 2*(u*r1+g*r2*v)))
                dm = host(xp.stack((self.dm, z, q)))
                atoms, surface = m._moment_derivatives(
                    .5*(dm+dm.swapaxes(-1, -2)), eg, ef, m._weight1*(ground+difference+transition))
                grad = atoms+m.surface.pullback(**surface)
            details.update(gradient=pv+grad, pv_gradient=pv, gostshyp_gradient=grad)
        return details
