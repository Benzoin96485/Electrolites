"""Variational pressure on a fixed surface in the native GFN AO basis."""
import numpy as np
import torch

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


class SurfacePressure:
    """Packed AO pair contractions with a device-local electronic functional."""

    def __init__(self, load, model):
        self.load, self.opts = load, model.opts
        n = load.mol.nao
        self.i, self.j = torch.tril_indices(n, n, device=self.opts['device'])
        self.scale = torch.ones(len(self.i), **self.opts)
        self.scale[self.i == self.j] = .5
        self.weight = model.value(load._weight)
        self.cache = None

    def integrals(self):
        if self.cache is not None:
            yield from self.cache
            return
        # The host pressure model already caches or streams the libcint
        # integrals. Reuse device copies when the packed arrays fit.
        keep = None
        if self.weight.is_cuda:
            size = 16*len(self.i)*len(self.weight)
            if size < .25*torch.cuda.mem_get_info(self.weight.device)[0]:
                keep = []
        for block, g, f in self.load._integrals(np):
            item = (block, torch.as_tensor(g, **self.opts), torch.as_tensor(f, **self.opts))
            if keep is not None:
                keep.append(item)
            yield item
        self.cache = keep

    def energy(self, dm):
        # Symmetrization makes the derivative w.r.t. the full AO matrix
        # equal to the Hermitian operator used in the Fock equation.
        packed = (dm[self.i, self.j]+dm[self.j, self.i])*self.scale
        value = 0.*packed.sum()
        for block, g, f in self.integrals():
            trace = packed @ f
            inv = _trace_inverse(trace, self.load.suppress_negative)
            value = value+self.weight[block] @ ((packed @ g)*inv)
        return value


@torch.enable_grad()
def polish(mf, eps, c, occ, dm, delta):
    """Finite-temperature Newton step for soft spin-polarized solutions."""
    from copy import copy
    from .gfn_stability import _Curvature
    point = copy(mf)
    point.mo_coeff, point.mo_energy = mf._numpy(c), mf._numpy(eps)
    point.occupations, point._spin_dm = mf._numpy(occ), dm
    op = _Curvature(point, 1.e-12)
    if not 0 < op.n <= 40:
        return None
    # If T maps a stability coordinate to a density variation, the
    # independent-particle response is -T T^T. The SCF residual potential
    # delta = F[D] - F_in has to be screened by I + T^T F' T.
    values, vectors = op.eigenpairs(op.n, 'dense', 1.e-9, 1)
    if values[0] <= 1.e-8:
        return None
    rhs = mf._numpy(op.pack_ao(delta))
    step = vectors.T@((vectors@rhs)/values)
    change = op.to_ao(op.unpack(op.m.value(step)))
    if float(change.abs().max()) < .1:
        return dm-change
    return None


def relax(mf, trial):
    """Orient the transfer using both signs of any negative curvature."""
    from copy import copy
    # A discrete surface lifts exact pi degeneracies. A transfer in the
    # current orbital frame can be far from either self-consistent state.
    # Use the existing fixed-number minimum search on a converged snapshot.
    point = copy(mf)
    point.converged, point.resolve_degeneracy = True, False
    best = point.minimum().mf
    if best is point:
        return trial, 0
    return best._spin_dm, best.cycles
