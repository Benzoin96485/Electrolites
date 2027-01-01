"""Variational pressure on a fixed surface in the native GFN AO basis."""
import numpy as np
import torch

from ._gfn_surface import PackedSurface
from .pressure import TRACE_WINDOW


def _trace_inverse(f, suppress_negative):
    """Differentiable S(|f|)/f with the MOIST smooth switch and signed traces."""
    low, high = TRACE_WINDOW
    a = f.abs()
    active = (f if suppress_negative else a) > low
    # Keep the fractional powers finite in both constant branches, including
    # the zero-density initial guess. Autograd also needs a finite Hessian.
    inside = (a > low) & (a < high)
    x = torch.where(inside, (a-low)/(high-low), .5)
    switch = torch.sigmoid(1.6*((1.-x)**(-.8)-x**(-.8)))
    r = torch.where(inside, switch, 1.)/torch.where(active, f, 1.)
    return torch.where(active, r, 0.)


class SurfacePressure(PackedSurface):
    """Electronic pressure term on the GFN device."""

    def __init__(self, load, model):
        super().__init__(model, len(load._weight), 2)
        self.load = load
        self.weight = model.value(load._weight)

    def _blocks(self):
        return self.load._integrals(np)

    def energy(self, dm):
        packed = self.pack(dm)
        value = 0.*packed.sum()
        for block, g, f in self.integrals():
            trace = packed @ f
            inv = _trace_inverse(trace, self.load.suppress_negative)
            value = value+self.weight[block] @ ((packed @ g)*inv)
        return value
