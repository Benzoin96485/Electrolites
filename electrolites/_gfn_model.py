"""Molecular GFN1/2-xTB energy functional in double precision.

Coordinate-independent AO contractions and order are in _gfn_basis.
The SCF driver and variational gradient are in gfn. Units are atomic.
"""
import numpy as np
import torch
from tad_mctc import data, ncoord

from .multipole import _I, _J

# Retain the eV convention of the fitted Hamiltonians (tblite 0.8.0,
# src/tblite/xtb/gfn{1,2}.f90). Newer CODATA choices shift total energies.
_EV_TO_EH = 1/27.21138505


def _second_moments(raw, shift, *, include_constant=True):
    """Packed (r+shift)_i (r+shift)_j integrals with one copy of each xy."""
    s, r, rr = raw
    x = shift[_I, None, None]
    y = shift[_J, None, None]
    result = rr[_I, _J]+x*r[_J]+y*r[_I]
    return result+x*y*s if include_constant else result


def _sum_by(x, index, size):
    return x.new_zeros((size, *x.shape[1:])).index_add(0, index, x)


def _hopping(basis, p):
    # Work on shell types to avoid Python loops over AO pairs.
    shell = p['shell']
    pair = p.get('kpair', {})
    kinds = [(basis.symbols[i], 'spd'[ang], bool(j > 0 and ang == 0 and basis.symbols[i] == "H"))
             for i, j, ang in zip(basis.atom, basis.slot, basis.ang)]
    labels = list(dict.fromkeys(kinds))
    idx = {k: i for i, k in enumerate(labels)}
    order = np.array([idx[k] for k in kinds])
    matrix = np.empty((len(labels),)*2)
    for i, (a, ang, pol) in enumerate(labels):
        for j, (b, m, pol2) in enumerate(labels[:i+1]):
            av = ((p['kpol'] if pol else shell[2*ang])
                  + (p['kpol'] if pol2 else shell[2*m]))/2
            if pol or pol2:
                k = av
            else:
                k = shell.get(ang+m, shell.get(m+ang, av))
                k *= pair.get(a+'-'+b, pair.get(b+'-'+a, 1.))
            matrix[i, j] = matrix[j, i] = k
    return matrix[np.ix_(order, order)], [not k[2] for k in kinds]


class Model:
    """Geometry-dependent integrals, interaction kernels and observables."""

    def __init__(self, basis, numbers, xyz, gfn, params, device, *,
                 spin_polarized=False, solvent=None, state='gsolv', model=None,
                 pressure=None, medium=None, field=None, field_origin=(0., 0., 0.),
                 qfield=None, point_charges=None, deriv=False):
        self.basis, self.gfn, self.p = basis, gfn, params
        self.element = params['element']
        self.opts = dict(device=device, dtype=torch.float64)
        self.n = len(numbers)
        self.z = torch.as_tensor(numbers, device=device, dtype=torch.long)
        self.x = self.value(xyz).requires_grad_(deriv)
        self.sh = torch.as_tensor(basis.shell, device=device)
        self.at = torch.as_tensor(basis.atom, device=device)
        self.ao = self.at[self.sh]
        self.ref = self.value(basis.refs)
        rank = 2 if gfn == 2 or qfield is not None else int(field is not None)
        self.raw = [self.value(m).requires_grad_(deriv) for m in basis.moments(rank)]
        self.s = self.raw[0]
        self.dr = self.x[:, None] - self.x[None, :]
        self.eye = torch.eye(self.n, device=device, dtype=torch.bool)
        self.r = (self.dr.square().sum(-1)+self.eye).sqrt()
        self.radii = data.radii.ATOMIC_RADII(**self.opts)[self.z]
        self.cn = ncoord.cn_d3(self.z, self.x,
                               ncoord.exp_count if gfn == 1 else ncoord.gfn2_count)
        self.h0 = self.h = self._hcore()
        self.field_op = self.qfield_op = None
        if field is not None or qfield is not None:
            # The basis integrals have a fixed origin at basis.center.
            # The positive cores carry shell valence charges.
            o = self.value(field_origin)
            shift = self.value(basis.center)-o
            pos = self.x[self.at]-o
            if field is not None:
                f = self.value(field)
                self.field_op = torch.einsum('x,xij->ij', f, self.raw[1])+(shift@f)*self.s
                self.field_core = -self.ref@(pos@f)
                self.h = self.h+self.field_op
            if qfield is not None:
                q = self.value(qfield)
                rr = _second_moments(self.raw, shift)
                self.qfield_op = torch.einsum('x,xij->ij', q, rr)
                self.qfield_core = -self.ref@((pos[:, _I]*pos[:, _J])@q)
                self.h = self.h+self.qfield_op
        self.gamma = self._gamma()
        self.embedding = None
        if point_charges is not None:
            from .gfn_point_charges import _Embedding
            self.embedding = _Embedding(self, point_charges)
            self.site_potential = self.embedding.potential()
            # q_s = n_ref,s - sum_{mu in s,nu} P_mu,nu S_mu,nu.
            v = self.site_potential[self.sh, None]*self.s
            self.h = self.h-.5*(v+v.T)
        self.gam3 = self.atoms('gam3')
        self.polarized = spin_polarized
        if spin_polarized:
            from .gfn_data import spin_constants
            a, ang = basis.atom, basis.ang
            onsite = spin_constants()[numbers[a, None]-1, ang[:, None], ang]
            self.exchange = self.value(np.where(a[:, None] == a, onsite, 0.))
        self.classical = {'repulsion': self._repulsion()}
        if gfn == 1:
            self.classical['halogen'] = self._halogen(numbers)
            self._init_d3(numbers, xyz, deriv)
        else:
            self.gam3 = self.gam3[self.at]*self.value(
                [self.p['thirdorder']['shell']['spd'[ang]] for ang in basis.ang])
            self._init_multipoles()
            self._init_d4()
        # Use the same surface for polarization and both pressure terms.
        self.moist = None
        if medium is not None:
            from ._gfn_moist import Polarization
            self.moist = Polarization(medium, self)
            if pressure is not None and pressure.surface is None:
                pressure.build(surface=medium._host)
        self.pressure = pressure
        self.gost = None
        if pressure is not None:
            from .pressure import GPA
            pressure.e_pv = pressure.pv*GPA*pressure.volume()
            self.classical['pv'] = self.value(pressure.e_pv)
            if pressure.gostshyp:
                from ._gfn_gostshyp import SurfacePressure
                self.gost = SurfacePressure(pressure, self)
        self.full_density = self.gost is not None or self.moist is not None
        self.solvent = None
        if solvent is not None and medium is None:
            if model == 'xtb-cosmo':
                from ._gfn_cosmo import COSMO
                self.solvent = COSMO(self, solvent)
            else:
                from ._gfn_alpb import ALPB
                self.solvent = ALPB(self, solvent, state)
            self.classical.update(self.solvent.classical)

    def value(self, x):
        return torch.as_tensor(x, **self.opts)

    def atoms(self, key):
        return self.value([self.element[s][key] for s in self.basis.symbols])

    def shells(self, key):
        return self.value(self.basis.shell_param(self.element, key))

    def _hcore(self):
        p = self.p['hamiltonian']['xtb']
        a, b = self.at[:, None], self.at[None, :]
        i, j = self.sh[:, None], self.sh[None, :]
        levels = _EV_TO_EH*(self.shells('levels')-self.shells('kcn')*self.cn[self.at])
        fac, val = _hopping(self.basis, p)
        val = self.value(val)
        en = self.atoms('en')[self.at]
        k = self.value(fac)*(1+p['enscale']*val[:, None]*val*(en[:, None]-en).square())
        if p['wexp']:
            zeta = self.shells('slater')
            k = k*(2*(zeta[:, None]*zeta).sqrt()/(zeta[:, None]+zeta))**p['wexp']
        poly = self.shells('shpoly')
        scale = 1+poly*torch.sqrt(self.r[a, b]/(self.radii[a]+self.radii[b]))
        h = (levels[:, None]+levels)*.5*scale*scale.T*k
        h = torch.where(a != b, h, 0.)+torch.diag(levels)
        return self.s*h[i, j]

    def _gamma(self):
        p = self.p['charge']['effective']
        hard = self.atoms('gam')[self.at]*self.shells('lgam')
        if p['average'] == 'harmonic':
            avg = 2/(1/hard[:, None]+1/hard)
        elif p['average'] == 'arithmetic':
            avg = .5*(hard[:, None]+hard)
        else:
            raise ValueError('unrecognized hardness averaging rule')
        g = p['gexp']
        rg = torch.where(self.eye, 0., self.r**g)
        return (rg[self.at[:, None], self.at]+avg**(-g))**(-1/g)

    def _repulsion(self):
        p = self.p['repulsion']['effective']
        z, alpha = self.atoms('zeff'), self.atoms('arep')
        power = p['kexp']
        if 'klight' in p:
            light = self.z <= 2
            power = torch.where(light[:, None] & light,
                                self.value(p['klight']), self.value(power))
        e = (z[:, None]*z/self.r
             * torch.exp(-(alpha[:, None]*alpha).sqrt()*self.r**power))
        return .5*torch.where((self.r <= 25.) & ~self.eye, e, 0.).sum()

    def _halogen(self, numbers):
        p = self.p['halogen']['classical']
        e = self.x.new_zeros(())
        xs = np.flatnonzero(np.isin(numbers, (17, 35, 53, 85)))
        ys = np.flatnonzero(np.isin(numbers, (7, 8, 15, 16)))
        if not (len(xs) and len(ys)):
            return e
        r = self.r.masked_fill(self.eye, torch.inf)
        strength = self.atoms('xbond')
        for x in xs:
            k = r[x].argmin()
            for y in ys:
                cos = (self.dr[x, k]@self.dr[x, y])/(r[x, k]*r[x, y])
                t = (p['rscale']*(self.radii[x]+self.radii[y])/r[x, y])**6
                f = strength[x]*t*(t-p['damping'])/(1+t*t)
                e = e + torch.where(r[x, y] <= 20., f*((1-cos)/2)**6, 0.)
        return e

    def _init_d3(self, numbers, xyz, deriv):
        from dftd3.interface import DispersionModel, RationalDampingParam
        params = RationalDampingParam(**self.p['dispersion']['d3'])
        d3 = DispersionModel(np.asarray(numbers, dtype=np.int32), xyz)
        out = d3.get_dispersion(params, grad=deriv)
        self.classical['dispersion'] = self.value(out['energy'])
        self.d3_gradient = out.get('gradient')

    def _init_d4(self):
        import tad_dftd4 as d4
        params = self.p['dispersion']['d4']
        if not params['sc']:
            raise ValueError('GFN2 requires self-consistent D4')
        p = {k: self.value(v) for k, v in params.items() if k != 'sc'}
        self.d4 = d4.model.D4Model(self.z, ref_charges='gfn2', **self.opts)
        self.d4_cn = ncoord.cn_d4(self.z, self.x)
        cutoff = d4.cutoff.Cutoff(disp2=50., disp3=25., **self.opts)
        unit = torch.ones_like(self.r)
        # Store the two-body energy per unit C6. Only the reference
        # weights change with density. ATM uses charge-independent C9.
        self.d4_factor = d4.dispersion.dispersion2(
            self.z, self.x, p, unit, d4.data.R4R2(**self.opts)[self.z],
            cutoff=cutoff.disp2, as_matrix=True)*.5
        p['s6'] = p['s8'] = self.x.new_zeros(())
        self.classical['atm'] = d4.dftd4(
            self.z, self.x, 0., p, model=self.d4, cutoff=cutoff,
            q=self.x.new_zeros(self.n)).sum()

    def _init_multipoles(self):
        # AO i on atom A uses moments about A. The conjugate ket term
        # enters through symmetrization of dE/dP in fock().
        origin = self.x[self.ao].T[:, :, None]-self.value(self.basis.center)[:, None, None]
        self.dip = self.raw[1]-origin*self.s
        rr = self.raw[2]-origin[:, None]*self.raw[1]-origin[None]*self.dip[:, None]
        eye = torch.eye(3, **self.opts)
        self.quad = 1.5*rr-.5*eye[:, :, None, None]*torch.einsum('kkij->ij', rr)
        self.dk, self.qk = self.atoms('dkernel'), self.atoms('qkernel')
        p = self.p['multipole']['damped']
        rad = self.atoms('mprad')
        rad = rad+(p['rmax']-rad)*torch.sigmoid(
            p['kexp']*(self.cn-self.atoms('mpvcn')-p['shift']))
        u = (rad[:, None]+rad)*.5/self.r
        w3 = (~self.eye)/((1+6*u**p['dmp3'])*self.r**3)
        w5 = (~self.eye)/((1+6*u**p['dmp5'])*self.r**5)
        rr = self.dr.unsqueeze(-1)*self.dr.unsqueeze(-2)
        self.qd = w3[:, :, None]*self.dr
        self.qq = w5[:, :, None, None]*rr
        self.dd = w5[:, :, None, None]*(eye*self.r.square()[:, :, None, None]-3*rr)

    def charges(self, dm):
        occ = (dm*self.s).sum(-1)
        return self.ref-_sum_by(occ, self.sh, len(self.ref))

    def populations(self, dm):
        """Independent variables of the self-consistent correction."""
        if self.polarized:
            spin = _sum_by(((dm[0]-dm[1])*self.s).sum(1), self.sh, len(self.ref))
            dm = dm.sum(0)
        out = [self.charges(dm)]
        if self.gfn == 2:
            for m in (self.dip, self.quad):
                out.append(-_sum_by((m*dm).sum(-1).movedim(-1, 0), self.ao, self.n))
        if self.full_density:
            out.append(dm)
        if self.polarized:
            out.append(spin)
        return tuple(out)

    def corrections(self, state, *, omit_reaction=False):
        q = state[0]
        atom = _sum_by(q, self.at, self.n)
        cubic = atom if self.gfn == 1 else q
        terms = {'second_order': .5*q@(self.gamma@q),
                 'third_order': self.gam3@cubic.pow(3)/3}
        if self.solvent is not None and not omit_reaction:
            terms.update(self.solvent.energy(atom))
        if self.moist is not None and not omit_reaction:
            terms['moist'] = self.moist.energy(state[-2 if self.polarized else -1])
        if self.gost is not None:
            terms['gostshyp'] = self.gost.energy(state[-2 if self.polarized else -1])
        if self.polarized:
            spin = state[-1]
            terms['spin'] = .5*spin@(self.exchange@spin)
        if self.gfn == 2:
            d, t = state[1:3]
            weights = self.d4.weight_references(self.d4_cn, atom)
            terms['dispersion'] = (self.d4_factor*self.d4.get_atomic_c6(weights)).sum()
            terms['multipole'] = (
                torch.einsum('ijx,i,jx->', self.qd, atom, d)
                + torch.einsum('ijxy,i,jxy->', self.qq, atom, t)
                + .5*torch.einsum('ijxy,ix,jy->', self.dd, d, d)
                + self.dk@d.square().sum(1)+self.qk@t.square().sum((1, 2)))
        return terms

    def energy(self, dm):
        terms = {**self.classical, 'one_electron': (dm*self.h0).sum(),
                 **self.corrections(self.populations(dm))}
        if self.embedding is not None:
            terms['point_charges'] = self.charges(dm.sum(0) if self.polarized else dm)@self.site_potential
        if self.field_op is not None:
            terms['field'] = (dm*self.field_op).sum()+self.field_core
        if self.qfield_op is not None:
            terms['qfield'] = (dm*self.qfield_op).sum()+self.qfield_core
        return terms

    def fock(self, state):
        # Differentiate the low-dimensional interaction energy. No SCF
        # history or AO Jacobian is retained on the autograd tape.
        with torch.enable_grad():
            var = [v.detach().requires_grad_() for v in state]
            potential = torch.autograd.grad(sum(self.corrections(var).values()), var)
        v = potential[0][self.sh, None]*self.s
        if self.gfn == 2:
            v = v+torch.einsum('ix,xij->ij', potential[1][self.ao], self.dip)
            v = v+torch.einsum('ixy,xyij->ij', potential[2][self.ao], self.quad)
        f = self.h-.5*(v+v.T)
        if self.full_density:
            f = f+potential[-2 if self.polarized else -1]
        if not self.polarized:
            return f
        w = potential[-1][self.sh, None]*self.s
        w = .5*(w+w.T)
        return torch.stack((f+w, f-w))

    def gradient(self, dm, weighted_dm):
        # Stationarity of the free energy removes occupied/virtual rotation
        # and occupation derivatives at fixed electron number.
        lagrangian = sum(self.energy(dm).values())-(weighted_dm*self.s).sum()
        dx, *dmom = torch.autograd.grad(lagrangian, [self.x, *self.raw])
        grad = dx.cpu().numpy()+self.basis.pullback([a.cpu().numpy() for a in dmom])
        if self.gfn == 1:
            grad += self.d3_gradient
        if self.moist is not None:
            grad += self.moist.medium.grad(dm.detach().cpu().numpy())
        if self.gost is not None:
            grad += self.pressure.grad(dm.detach().cpu().numpy())
        elif self.pressure is not None:
            from .pressure import GPA
            grad += self.pressure.pv*GPA*self.pressure.surface.volume_gradient()
        if not np.isfinite(grad).all():
            raise RuntimeError('nonfinite native GFN gradient')
        return grad
