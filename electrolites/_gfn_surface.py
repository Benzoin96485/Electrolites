"""Packed surface moments and finite-temperature SCF corrections for GFN."""
from copy import copy

import torch


class PackedSurface:
    """Hermitian AO pair contractions on the electronic device."""

    def __init__(self, model, npoints, channels):
        self.opts = model.opts
        n = model.basis.nao
        self.i, self.j = torch.tril_indices(n, n, device=model.opts['device'])
        self.scale = torch.ones(len(self.i), **self.opts)
        self.scale[self.i == self.j] = .5
        self.size = 8*len(self.i)*npoints*channels
        self.cache = None

    def pack(self, dm):
        # Symmetrization gives the Hermitian operator when differentiated
        # with respect to the full AO density, including both triangles.
        return (dm[self.i, self.j]+dm[self.j, self.i])*self.scale

    def integrals(self):
        if self.cache is not None:
            yield from self.cache
            return
        # The host models already cache or stream libcint integrals.
        # Keep a device copy only if the full set of blocks fits easily.
        keep = None
        if self.scale.is_cuda and self.size < .25*torch.cuda.mem_get_info(self.scale.device)[0]:
            keep = []
        for block, g, f in self._blocks():
            item = (block, torch.as_tensor(g, **self.opts),
                    torch.as_tensor(f, **self.opts) if f is not None else None)
            if keep is not None:
                keep.append(item)
            yield item
        self.cache = keep


@torch.enable_grad()
def polish(mf, eps, c, occ, dm, delta):
    """Finite-temperature Newton step for soft spin-polarized solutions."""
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
    # A discrete surface lifts exact pi degeneracies. A transfer in the
    # current orbital frame can be far from either self-consistent state.
    # Use the existing fixed-number minimum search on a converged snapshot.
    point = copy(mf)
    point.converged, point.resolve_degeneracy = True, False
    best = point.minimum().mf
    if best is point:
        return trial, 0
    return best._spin_dm, best.cycles
