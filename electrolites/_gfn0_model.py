"""GFN0-xTB electronic, charge and molecular energy terms in atomic units."""
from math import pi, sqrt

import numpy as np
import torch

from ._gfn_model import _EV_TO_EH


def _eeq(r, charge, chi, kcn, gamma, width, cn, reaction=None):
    """Constrained Gaussian-charge equilibration. Retain the solve for AD."""
    n = len(chi)
    spread = width.square()
    j = torch.erf(r/(spread[:, None]+spread).sqrt())/r
    j = j.diagonal_scatter(gamma+sqrt(2/pi)/width)
    a = j if reaction is None else j+reaction
    one = chi.new_ones(n, 1)
    matrix = torch.cat((torch.cat((a, one), dim=1),
                        torch.cat((one.T, chi.new_zeros(1, 1)), dim=1)))
    # Keep an isolated atom differentiable even at exactly zero CN.
    linear = chi-kcn*cn/(cn.clamp_min(1.e-30).sqrt()+1.e-14)
    rhs = torch.cat((-linear, chi.new_tensor([charge])))
    result = torch.linalg.solve(matrix, rhs)
    if not float((matrix@result-rhs).detach().abs().max()) <= 1.e-9:
        raise RuntimeError('inaccurate GFN0 charge-equilibration solve')
    q = result[:-1]
    return q, q@(.5*(j@q)+linear), matrix


def _pair_factors(numbers):
    """Metal-metal exceptions and angular-shell constants."""
    z = np.asarray(numbers)
    metal = ((z >= 21) & (z <= 29)) | ((z >= 39) & (z <= 47)) | ((z >= 57) & (z <= 79))
    coin = np.isin(z, (29, 47, 79))
    return np.where(coin[:, None] & coin, .9, np.where(metal[:, None] & metal, 1.1, 1.))


class Model0:
    """Geometry-dependent GFN0 terms, with two independent EEQ systems."""

    def __init__(self, basis, numbers, xyz, parameters, device, *, solvent=None,
                 state='gsolv', model=None, deriv=False):
        self.gfn = 0
        self.basis = basis
        self.element, self.bond_coeff = parameters
        self.opts = dict(device=device, dtype=torch.float64)
        self.z = torch.as_tensor(numbers, device=device, dtype=torch.long)
        self.n = len(numbers)
        self.x = self.value(xyz).requires_grad_(deriv)
        self.s = self.value(basis.moments(0)[0]).requires_grad_(deriv)
        self.at = torch.as_tensor(basis.atom, device=device)
        self.sh = torch.as_tensor(basis.shell, device=device)
        self.ao = self.at[self.sh]
        self.dr = self.x[:, None]-self.x[None, :]
        self.eye = torch.eye(self.n, dtype=torch.bool, device=device)
        self.r = (self.dr.square().sum(-1)+self.eye).sqrt()
        self.radii = self.atoms('atomicRad')
        self.pauling = self.atoms('paulingEN')
        self.en = self.atoms('electronegativity')
        charge = basis.mol.charge
        self.cn, covalent = self._coordination()
        self.d4_q, _, self.d4_kkt = _eeq(
            self.r, charge, self.atoms('d4_chi'), self.atoms('d4_kcn'),
            self.atoms('d4_gam'), self.atoms('d4_alp'), self.cn)
        self.classical = {'repulsion': self._repulsion(), 'short_range': self._short_range(),
                          'dispersion': self._d4(covalent)}
        self.solvent = reaction = None
        if solvent is not None:
            from ._gfn_alpb import ALPB
            from .gfn0_data import solvent_parameters, xtb_cosmo_parameters
            read = xtb_cosmo_parameters if model == 'xtb-cosmo' else solvent_parameters
            self.solvent = alpb = ALPB(self, solvent, state, parameters=read(solvent))
            reaction = alpb.matrix+torch.diag(2*alpb.hydrogen)
            self.classical.update(alpb.classical)
        self.q, self.classical['electrostatic'], self.kkt = _eeq(
            self.r, charge, self.atoms('eeqChi'), self.atoms('eeqkCN'),
            self.atoms('eeqGam'), self.atoms('eeqAlp'), self.cn, reaction)
        if self.solvent is not None:
            self.classical.update(self.solvent.energy(self.q))
        self.h = self._hcore(numbers)

    def value(self, data):
        return torch.as_tensor(data, **self.opts)

    def atoms(self, key):
        return self.value([self.element[s][key] for s in self.basis.symbols])

    def shells(self, key):
        return self.value(self.basis.shell_param(self.element, key))

    def _coordination(self):
        radii = self.atoms('covalentRadD3')
        pair = .5*torch.erfc(7.5*(self.r/(radii[:, None]+radii)-1.))
        pair = pair.masked_fill(self.eye | (self.r > 40.), 0.)
        raw = pair.sum(1)
        cap = self.value(8.)
        # softplus(cap)-softplus(cap-raw), avoiding loss of the tiny
        # coordination number of distant atoms before taking its root.
        cn = -torch.log1p(torch.sigmoid(cap)*torch.expm1(-raw))
        delta = abs(self.pauling[:, None]-self.pauling)
        weight = 4.10451*torch.exp(-.5*((delta+19.08857)/11.28174).square())
        return cn, (pair*weight).sum(1)

    def _repulsion(self):
        z, a = self.atoms('repZeff'), self.atoms('repAlpha')
        d2 = (self.en[:, None]-self.en).square()
        k = (a[:, None]*a).sqrt()*(1-.0009*d2*(1+d2))
        pair = z[:, None]*z*torch.exp(-k*self.r**1.5)/self.r
        return .5*pair.masked_fill(self.eye | (self.r > 40.), 0.).sum()

    def _short_range(self):
        mask = (self.z >= 5) & (self.z <= 9)
        keep = ((self.r.square() < 200.) & mask[:, None] & mask
                & (self.z[:, None] != self.z))
        en = self.atoms('bond_en')
        r0 = self.atoms('bond_r0')+.0537+self.atoms('bond_cnfak')*self.cn
        u, v = self.bond_coeff
        d = abs(en[:, None]-en)
        r0 = (r0[:, None]+r0)*(1.-.01*d*(u+v*d))
        k = 3.4847*(1+.5097*(self.pauling[:, None]-self.pauling).square())
        pair = -.0129*torch.exp(-k*(self.r-r0).square())
        return .5*torch.where(keep, pair, 0.).sum()

    def _d4(self, cn):
        import tad_dftd4 as d4
        model = d4.model.D4Model(self.z, ga=3., gc=2., wf=6., ref_charges='eeq', **self.opts)
        weights = model.weight_references(cn, self.d4_q)
        c6 = model.get_atomic_c6(weights)
        params = {k: self.value(v) for k, v in dict(s6=1., s8=2.85, a1=.8, a2=4.6).items()}
        return d4.dispersion.dispersion2(
            self.z, self.x, params, c6, d4.data.R4R2(**self.opts)[self.z],
            cutoff=self.value(60.)).sum()

    def _hcore(self, numbers):
        a, b = self.at[:, None], self.at[None, :]
        i, j = self.sh[:, None], self.sh[None, :]
        q = self.q[self.at]
        onsite = _EV_TO_EH*(self.shells('levels')-self.shells('kcn')*self.cn[self.at]
                            -self.shells('kq')*q-self.atoms('kQAtom')[self.at]*q.square())
        ang = self.basis.ang
        factor = self.value(np.array([2., 2.4868, 2.27])[ang])
        en = self.value(np.array([.6, -.1, -.2])[ang])
        d2 = (self.en[a]-self.en[b]).square()
        scale = (1+.005*(en[:, None]+en)*d2*(1+4*d2))
        diffuse = self.shells('diffuse')
        switch = self.value([1., 1.1241, 0.])[(diffuse[:, None]+diffuse).long()]
        z = self.shells('slater')
        radius = torch.sqrt(self.r[a, b]/(self.radii[a]+self.radii[b]))
        radial = 1+self.shells('shpoly')*radius
        h = (.5*(onsite[:, None]+onsite)*.5*(factor[:, None]+factor)
             * scale*switch*self.value(_pair_factors(numbers))[a, b]
             * (2*(z[:, None]*z).sqrt()/(z[:, None]+z))*radial*radial.T)
        h = h.masked_fill(a == b, 0.)+torch.diag(onsite)
        return self.s*h[i, j]

    def energy(self, dm):
        return dict(self.classical, hamiltonian=(dm*self.h).sum())

    def gradient(self, dm, weighted):
        functional = sum(self.energy(dm).values())-(weighted*self.s).sum()
        dx, ds = torch.autograd.grad(functional, (self.x, self.s))
        g = dx.cpu().numpy()+self.basis.pullback([ds.cpu().numpy()])
        if not np.isfinite(g).all():
            raise RuntimeError('nonfinite GFN0 gradient')
        return g
