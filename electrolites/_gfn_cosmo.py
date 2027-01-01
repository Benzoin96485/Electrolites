"""Self-consistent xTB 6.8.0 COSMO for GFN1 and GFN2.

Dense domain decomposition in real solid harmonics. See
docs/M6_GFN_COSMO.md for the equations, parameters and limitations.
"""
from math import factorial, pi, sqrt

from pyscf.dft.gen_grid import MakeAngularGrid
import torch

from ._gfn_alpb import _surface
from .gfn0_data import _BOHR, xtb_cosmo_parameters

_LMAX = 6


def _solid(v):
    """Real orthonormal r**l Y_lm, including at poles and the origin."""
    x, y, z = v.unbind(-1)
    r2 = v.square().sum(-1)
    # Cartesian recurrence for unnormalised regular solid harmonics.
    # Each m>0 contributes the real and imaginary components. Using this
    # same order for testing and expansion leaves the potential invariant.
    one = torch.ones_like(x)
    c, s = one, torch.zeros_like(x)
    terms = []
    for m in range(_LMAX+1):
        if m:
            c, s = (2*m-1)*(x*c-y*s), (2*m-1)*(y*c+x*s)
        for seed in ((c, s) if m else (c,)):
            prev, cur = None, seed
            for l in range(m, _LMAX+1):
                norm = sqrt((2 if m else 1)*(2*l+1)*factorial(l-m)/(4*pi*factorial(l+m)))
                terms.append(norm*cur)
                if l < _LMAX:
                    nxt = (2*l+1)*z*cur
                    if prev is not None:
                        nxt = nxt - (l+m)*r2*prev
                    prev, cur = cur, nxt/(l+1-m)
    return torch.stack(terms, -1)


def _reaction(model, radius, *, with_mask=False):
    """Conductor reaction potentials at all sites for unit atomic charges."""
    grid = model.value(MakeAngularGrid(110))
    nodes, weight = grid[:, :3], 4*pi*grid[:, 3]
    project = _solid(nodes).T*weight
    n, nh = model.n, len(project)

    # d[i,g,j] is the distance from node g on sphere i to centre j.
    offset = radius[:, None, None]*nodes
    d = torch.linalg.vector_norm(model.dr[:, None] + offset[:, :, None], dim=-1)
    u = ((1-d/radius)/.2).clamp(0, 1)
    chi = (u**3*(10+u*(6*u-15))).masked_fill(model.eye[:, None], 0.)
    cover = chi.sum(-1)
    exposed = (1-cover).clamp_min(0.)
    # A node coinciding with another centre is buried and contributes zero.
    rhs = -project@(exposed[..., None]/d.masked_fill(exposed[..., None] == 0, 1.))

    # Absorb 4*pi/(2*l+1) into the unknowns. Only intersecting pairs
    # need a harmonic expansion about the neighbouring centre.
    i, j = torch.where((radius[:, None]+radius > model.r) & ~model.eye)
    v = (model.dr[i, j, None]+offset[i])/radius[j, None, None]
    share = chi[i, :, j]/cover[i].clamp_min(1.)
    blocks = project@(_solid(v)*share[..., None])
    coupling = blocks.new_zeros(n, n, nh, nh)
    coupling[i, j] = blocks
    lhs = torch.eye(n*nh, **model.opts)-coupling.transpose(1, 2).reshape(n*nh, n*nh)
    amplitudes = torch.linalg.solve(lhs, rhs.reshape(n*nh, n))
    result = amplitudes[::nh]/sqrt(4*pi)
    return (result, cover > 1.) if with_mask else result


class COSMO:
    """Finite dielectric screening and xTB solvent-accessible surface term."""

    def __init__(self, model, solvent):
        params = xtb_cosmo_parameters(solvent, gfn=model.gfn)
        z = model.z-1
        eps, scale = params['alpb'][:2]
        radius = model.value(params['radii'])[z]/_BOHR
        response, overlap = _reaction(model, scale*radius, with_mask=True)
        # The discrete system is nonsymmetric. The variation with charge
        # contains the direct and transpose responses at every SCC step.
        self.matrix = (.5*(1-1/eps))*(response+response.T)
        self.surface, mask = _surface(model, radius+params['cds'][0]/_BOHR, with_mask=True)
        self.surface_masks = {'solvent-accessible area cutoff': mask,
                              'COSMO overlap normalization': overlap}
        tension = model.value(params['cds'][1:95])[z]
        self.classical = {'cavity': 1.e-5*(self.surface@tension)}

    def energy(self, charges):
        return {'electrostatic_solvation': .5*charges@(self.matrix@charges)}
