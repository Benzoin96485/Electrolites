"""Packed RHF, UHF and high-spin ROHF iterative triples on CPU and CUDA.

This independent determinant projection is intended for small systems.
Use cc_triples.IterativeCC for the spin-adapted closed-shell tensor path.
See docs/M5_PROJECTED_TRIPLES.md for conventions and resource estimates.
"""
from dataclasses import replace

from .ccsdtq import CCSDTQ

__all__ = ['ProjectedTriples']

_METHODS = ('cisdt', 'cc3', 'ccsdt-1a', 'ccsdt-1b', 'ccsdt-2', 'ccsdt-3', 'ccsdt-4', 'ccsdt')


class ProjectedTriples(CCSDTQ):
    """Real, spin-conserving CISDT or coupled cluster through triples.

    Select a method explicitly. The device, orbital indices, integral
    transformations, energy and residual tolerances follow CCSDTQ. Use
    estimate() first. The largest ket contains ranks through five.
    Amplitudes are packed coefficients of T|0> or C|0> without the
    reference. CISDT follows the reference-connected eigenvector with
    intermediate normalization and can converge to an excited root.
    """

    _order = 3

    def __init__(self, mf, method, frozen=None, auxbasis=None, *, device='auto', coupling=1.0):
        self._method = str(method).lower()
        if self._method not in _METHODS:
            raise ValueError(f'method must be one of {_METHODS}')
        super().__init__(mf, frozen, auxbasis, device=device, coupling=coupling)

    @property
    def method(self):
        return self._method

    @property
    def _label(self):
        return self.method.upper()

    def _configuration(self):
        return super()._configuration(), self.method

    def _projection(self, layout, fock, eri, xp):
        from ._ccsdtq_ops import TriplesProjection
        return TriplesProjection(layout, fock, eri, xp, self.method)

    def estimate(self):
        """Allow for additional projected sources and the linear Fock action."""
        plan = super().estimate()
        if self.method not in ('ccsdt', 'cisdt'):
            field = 'device_mb' if self.device == 'cuda' else 'host_mb'
            kets = 3 if self.method == 'cc3' else 2
            extra = 8.e-6*(kets*plan.ket_size+8*(plan.amplitudes+1))
            plan = replace(plan, **{field: getattr(plan, field)+extra})
        if self.method not in ('ccsdt-4', 'ccsdt', 'cisdt'):
            layout, _ = self._space()
            # Construction, duplicate reduction and sparse Fock blocks.
            links = sum(n[1] for n in layout.nlinks)*1.e-6
            plan = replace(plan, host_mb=plan.host_mb+56*links,
                           device_mb=plan.device_mb+(24*links if self.device == 'cuda' else 0.))
        return plan
