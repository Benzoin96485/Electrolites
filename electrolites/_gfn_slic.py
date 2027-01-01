"""Implicit PyTorch response of the nonlinear SLIC surface charges."""
import torch

from .moist import _Interface
from .moist_slic import _solve


class Interface(_Interface):
    """Reuse the MOIST residual, Jacobian and line search on the SCF device."""

    def __init__(self, medium, model):
        source = medium.model
        self.xp = torch
        self.f, self.shape = source.f, source.shape
        self.t = model.value(source.t)
        self.area = model.value(source.area)
        self.q = None
        self.newton_tol = medium.newton_tol
        self.newton_maxiter = medium.newton_maxiter
        self.newton_info = dict(solves=0, iterations=0)

    def _factor(self, jac):
        return lambda rhs, trans=0: torch.linalg.solve(jac.T if trans else jac, rhs)


class Charges(torch.autograd.Function):
    """Differentiate the converged implicit equation, including its adjoint."""

    @staticmethod
    def forward(ctx, vn, interface):
        q = _solve(interface, vn)
        # A warm start is useful for the next SCF cycle but must carry
        # neither the output's grad_fn nor the current autograd tape.
        interface.q = q.detach()
        ctx.interface = interface
        ctx.save_for_backward(vn, q)
        return q

    @staticmethod
    def backward(ctx, weight):
        # R(q,vn) = 0 has derivatives J and -diag(c). Recomputing J
        # with the returned q lets autograd include the charge response
        # in a second derivative, without retaining the Newton iterations.
        vn, q = ctx.saved_tensors
        _, _, _, c, jac, _ = ctx.interface._linear(q, vn)
        return c*ctx.interface._factor(jac)(weight, 1), None
