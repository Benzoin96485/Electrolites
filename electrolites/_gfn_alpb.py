"""Self-consistent analytical linearized Poisson–Boltzmann solvation.

See Ehlert et al., JCTC 17 (2021), doi:10.1021/acs.jctc.1c00471.
All geometry-dependent terms participate in the analytic gradient.
"""
from math import log, pi

from pyscf.dft.gen_grid import MakeAngularGrid
import torch

from .gfn_data import alpb_parameters

# Unit conventions of the solvation parameter set (CODATA 2018).
_BOHR = .529177210903
_KCAL = 627.509474063
_KT = 298.15*1.380649e-23/4.3597447222071e-18


def _shift(params, state):
    mass, density, kcal = params
    out = kcal/_KCAL
    if state in ('bar1mol', 'reference'):
        out += _KT*log(8.314462618*298.15/100)
    if state == 'reference':
        out += _KT*log(1000*density/mass)
    return out


def _cm5(model, coeff):
    # Differences of CM5 element constants with six fitted exceptions.
    a = model.value(coeff)
    pairs = a[:, None]-a
    for i, j, p in [(1, 6, .0502), (1, 7, .1747), (1, 8, .1671),
                    (6, 7, .0556), (6, 8, .0234), (7, 8, -.0346)]:
        pairs[i-1, j-1], pairs[j-1, i-1] = p, -p
    z = model.z-1
    delta = model.r-model.radii[:, None]-model.radii
    return (pairs[z[:, None], z]*torch.exp(-2.474*_BOHR*delta)).sum(1)


def _descreen(model, radius, screen, offset):
    # Integrate 1/r^4 over each neighbor's descreening sphere outside
    # atom i's own radius. The same limits apply to intersecting spheres.
    r = model.r
    rho = screen*radius
    upper = r+rho
    lower = torch.maximum(radius[:, None], r-rho)
    integral = ((1/lower-1/upper)
                + (rho.square()-r.square())*(lower.pow(-2)-upper.pow(-2))/(4*r)
                - torch.log(upper/lower)/(2*r))
    keep = (upper > lower) & ~model.eye & (r <= 35/_BOHR)
    shifted = radius-offset*.1/_BOHR
    psi = .5*shifted*torch.where(keep, integral, 0.).sum(1)
    return shifted, psi*(1-.8*psi+4.85*psi.square())


def _size(model, rad):
    # Equivalent electrostatic size from moments of overlapping spheres.
    vol = rad.pow(3)
    x = model.x-(vol@model.x)/vol.sum()
    diag = vol@(x.square().sum(1)+.4*rad.square())
    inertia = diag*torch.eye(3, **model.opts)-x.T@(vol[:, None]*x)
    return torch.linalg.det(inertia)**(1/6)/(.4*vol.sum()).sqrt()


def _surface(model, radius, points=230, *, with_mask=False):
    # Numerical solvent-accessible area using a smoothed cubic switch.
    # Integrating r^2 times its radial derivative gives R^2 + w^2/5.
    grid = model.value(MakeAngularGrid(points))
    w = .3/_BOHR
    xyz = grid[:, :3]
    weight = (4*pi)*grid[:, 3]
    block = max(1, 300000//(points*model.n))
    areas, masks = [], []
    for i in range(0, model.n, block):
        rows = slice(i, i+block)
        vec = (model.dr[rows, None, :, :]
               + radius[rows, None, None, None]*xyz[:, None, :])
        dist = torch.linalg.vector_norm(vec, dim=-1)
        u = ((dist-radius)/w).clamp(-1, 1)
        expose = (.5+.75*u-.25*u**3).masked_fill(model.eye[rows, None], 1.)
        visible = expose.prod(dim=-1)
        keep = visible > 1.e-6
        areas.append(torch.where(keep, visible, 0.)@weight)
        if with_mask:
            masks.append(keep)
    value = (radius.square()+w**2/5)*torch.cat(areas)
    return (value, torch.cat(masks)) if with_mask else value


class ALPB:
    """Molecular P16 kernel, finite-size correction and cavity terms."""

    def __init__(self, model, solvent, state, *, parameters=None):
        p = alpb_parameters(model.gfn, solvent) if parameters is None else parameters
        z = model.z-1
        radius = model.value(p['radii'])[z]/_BOHR
        dielectric, scale, offset = p['alpb'][:3]
        screen = model.value(p['alpb'][3:])[z]
        self.size = _size(model, radius)
        r = model.r.masked_fill(model.eye, 0.)
        shifted, x = _descreen(model, radius, screen, offset)
        if model.gfn == 0 and offset == 0:
            # In RbH/water tanh(x) rounds to 1. Compute 1/sqrt(B)
            # directly from 1-tanh(x) = 2/(1+exp(2x)) and scale the
            # P16 kernel to stay finite in the infinite-radius limit.
            self.log_born = (.5*scale*radius).log()+torch.logaddexp(2*x, torch.zeros_like(x))
            self.born = self.log_born.exp()
            u = (-.5*self.log_born).exp()
            inverse = u[:, None]*u
            kernel = inverse/(r*inverse+(1+(1.028/16)*r*inverse)**-16)
        else:
            self.born = scale/(1/shifted-x.tanh()/radius)
            b = (self.born[:, None]*self.born).sqrt()
            kernel = 1/(r+b*(1+(1.028/16)*r/b)**-16)
        beta = .571412/dielectric
        self.matrix = ((1/dielectric-1)/(1+beta))*(kernel+beta/self.size)
        self.cm5 = _cm5(model, p['cm5']) if model.gfn == 1 else 0.
        rs = radius + p['cds'][0]/_BOHR
        tension, hbond = model.value(p['cds'][1:]).view(2, 94)[:, z]
        self.surface, mask = _surface(model, rs, with_mask=True)
        self.surface_masks = {'solvent-accessible area cutoff': mask,
                              'ALPB descreening cutoff': model.r <= 35/_BOHR}
        self.hydrogen = -hbond.square()*self.surface/(4*pi*_KCAL*rs.square())
        self.classical = {'cavity': 1.e-5*(self.surface@tension),
                          'shift': model.value(_shift(p['shift'], state))}

    def energy(self, charges):
        q = charges+self.cm5
        return {'electrostatic_solvation': .5*q@(self.matrix@q),
                'hydrogen_bond': self.hydrogen@q.square()}
