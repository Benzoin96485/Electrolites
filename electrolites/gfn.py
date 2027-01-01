"""Native molecular GFN1/2-xTB, valence SCF and variational gradients.

See docs/M6_GFN.md for conventions, validation and optional data packages.
"""
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from functools import cached_property
from numbers import Real

import numpy as np
from scipy.special import expit, xlogy
import torch

from ._gfn_basis import Basis
from ._gfn_model import Model, _sum_by
from .gfn_parameters import parameters as read_parameters
from .xtb import _integer, _positive, _molecule, _KB, _solvation


def _fermi(eps, n, kT):
    """One spin channel. Work relative to the Fermi gap to avoid cancellation."""
    if n == 0 or n == len(eps):
        return np.full_like(eps, float(n > 0))
    if kT == 0 or eps[n]-eps[n-1] > 80*kT:
        return (np.arange(len(eps)) < n).astype(float)
    delta = (eps-.5*(eps[n-1]+eps[n]))/kT
    lo, hi = -50., 50.
    # Use particle-hole balance so nearly filled levels retain precision.
    for _ in range(55):
        mu = .5*(lo+hi)
        if expit(mu-delta[n:]).sum() > expit(delta[:n]-mu).sum():
            hi = mu
        else:
            lo = mu
    return expit(mu-delta)


def _density(c, occ):
    return (c*occ[..., None, :])@c.mT


def _thermal(f, kt):
    return kt*float((xlogy(f, f)+xlogy(1-f, 1-f)).sum())


def _vec(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def _split(x, shapes):
    return tuple(t.view_as(v) for t, v in zip(x.split([v.numel() for v in shapes]), shapes))


class _Mixer:
    """Anderson mixing of the independent electronic variables."""

    def __init__(self, size=10):
        self.history = deque(maxlen=size)

    def update(self, x, residual):
        self.history.append((x+.4*residual, residual))
        if len(self.history) == 1:
            return self.history[0][0]
        candidate, error = (torch.stack(v) for v in zip(*self.history))
        gram = error@error.T
        g = gram.detach().cpu().numpy()
        # Scale before regularization. An absolute floor on the diagonal
        # would turn mixing off just before reaching tight thresholds.
        norm = np.sqrt(np.maximum(g.diagonal(), 1.e-40))
        a = g/np.outer(norm, norm) + 1.e-12*np.eye(len(g))
        w = np.linalg.solve(a, 1/norm)/norm
        w /= w.sum()
        if np.max(np.abs(w)) > 1.e3:
            self.history.clear()
            return candidate[-1]
        return candidate.new_tensor(w)@candidate


class GFN:
    """GFN1 or GFN2 calculation on a PySCF molecule.

    The molecule supplies nuclear positions, elements, charge and spin.
    Its AO basis is ignored. The default 300 K electronic temperature
    gives a Helmholtz free energy in Hartree. Gradient units are Eh/Bohr.
    A named solvent enables self-consistent ALPB. Use state='gsolv',
    'bar1mol' or 'reference' for the solution standard state.
    For xTB COSMO, set model='xtb-cosmo' and supply a solvent name,
    a dielectric constant or 'infinity' (see docs/M6_GFN_COSMO.md).
    For static cavity work, pv is a pressure in GPa. The default is
    SvdW-DROP with MOIST GAUSS radii. Set gostshyp in GPa for a
    density-dependent pressure term, alone or together with pv.
    See docs/M6_GFN_PV.md and docs/M6_GFN_GOSTSHYP.md.
    """

    def __init__(self, mol, gfn=2, *, parameters=None, layout='dxtb', device='cpu',
                 temperature=300., max_cycle=250, conv_tol=1.e-10,
                 spin_polarized=False, resolve_degeneracy=True, expansion='separate',
                 solvent=None, state='gsolv', model=None, pv=None, gostshyp=None,
                 pressure_options=None):
        self.mol = mol
        self.gfn = _integer('gfn', gfn, 1, 2)
        self.model = 'alpb' if solvent is not None and model is None else model
        self.solvent, self.state = solvent, state
        self.pv, self.gostshyp = pv, gostshyp
        self.pressure_options = deepcopy(pressure_options)
        self.params = read_parameters(gfn, parameters, layout=layout)
        if not isinstance(spin_polarized, bool):
            raise ValueError('spin_polarized must be a bool')
        self.spin_polarized = spin_polarized
        if expansion != 'separate' and not (gfn == 1 and expansion == 'shared'):
            raise ValueError("use 'separate' or, for GFN1, 'shared' 4sp/5sp exponents")
        self.expansion = expansion
        if not isinstance(resolve_degeneracy, bool):
            raise ValueError('resolve_degeneracy must be a bool')
        self.resolve_degeneracy = resolve_degeneracy
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('GFN supports CPU and CUDA')
        self.temperature = temperature
        self.max_cycle = max_cycle
        self.conv_tol = conv_tol
        self.converged = False
        self.e_tot = None
        self._setup()

    def _pressure_model(self, *, electronic=False):
        if self.pv is None and self.gostshyp is None:
            if self.pressure_options is not None:
                raise ValueError('pressure_options require pv or gostshyp in GPa')
            return None
        if self.model is not None:
            raise ValueError('GFN pressure requires a vacuum reference without ALPB or xTB COSMO')
        for name, p in (('pv', self.pv), ('gostshyp', self.gostshyp)):
            if p is not None and (isinstance(p, bool) or not isinstance(p, Real)):
                raise ValueError(f'{name} must be a finite, non-negative pressure in GPa')
        from .moist_radii import RadiiSet
        from .pressure import Pressure
        options = {} if self.pressure_options is None else self.pressure_options
        allowed = {'cavity', 'radii_table', 'lebedev_order', 'wleb_prune', 'drop_tolerance',
                   'cut_f', 'cut_a', 'cfc', 'blend'}
        if self.gostshyp is not None:
            allowed.add('suppress_negative')
        if not isinstance(options, Mapping) or set(options)-allowed:
            raise ValueError('use a mapping of static cavity options for pressure_options')
        opts = dict(options)
        cavity = opts.pop('cavity', 'DROP')
        if not isinstance(cavity, str) or cavity.upper() not in ('DROP', 'CFC-DROP', 'ISWIG'):
            raise ValueError('GFN pressure supports static DROP, CFC-DROP and ISWIG cavities')
        cavity = cavity.upper()
        opts.setdefault('radii_table', RadiiSet())
        opts.setdefault('lebedev_order', 21)
        if cavity != 'ISWIG':
            opts.update(scheme='ORCA7')
            opts.setdefault('wleb_prune', 2)
        elif 'blend' in opts:
            raise ValueError('blend is specific to SvdW-DROP')
        mol = self.mol
        if electronic and self.gostshyp is not None:
            # The basis object uses a translated origin for its multipoles.
            # Put its AO contractions and the cavity in the same input frame.
            mol = self.basis.mol.set_geom_(self.xyz, unit='bohr', symmetry=False, inplace=False)
            mol.max_memory = self.mol.max_memory
        return Pressure(mol, pv=self.pv or 0., gostshyp=self.gostshyp or 0.,
                        surface_discretization_method=cavity, **opts)

    def _setup(self):
        self.solvent, state = _solvation('native', self.gfn, self.model, self.solvent, self.state)
        self.state = state or 'gsolv'
        self.z, self.xyz, self.charge, self.spin = _molecule(self.mol)
        self._parameters = read_parameters(self.gfn, self.params)
        self.basis = Basis(self.z, self.xyz, self.charge, self.spin,
                           self._parameters['element'], self.expansion)
        self.nelec = self.basis.nelec
        self.with_pressure = self._pressure_model(electronic=True)
        self.__dict__.pop('_model', None)

    @cached_property
    def _model(self):
        return Model(self.basis, self.z, self.xyz, self.gfn, self._parameters, self.device,
                     spin_polarized=self.spin_polarized, solvent=self.solvent, state=self.state,
                     model=self.model, pressure=self.with_pressure)

    @staticmethod
    def _numpy(x):
        return x.detach().cpu().numpy().copy()

    def get_ovlp(self):
        return self._numpy(self._model.s)

    def get_hcore(self):
        return self._numpy(self._model.h)

    def _solve(self, fock, ortho):
        eps, rot = torch.linalg.eigh(ortho.T@fock@ortho)
        coeff = ortho@rot
        levels = np.broadcast_to(self._numpy(eps), (2, eps.shape[-1]))
        f = np.stack([_fermi(e, n, self._kt) for e, n in zip(levels, self.nelec)])
        occ = fock.new_tensor(f)
        spin_dm = _density(coeff, occ)
        return eps, coeff, occ, spin_dm

    def _initial(self, dm0):
        m = self._model
        shape = ((2,) if self.spin_polarized else ())+tuple(m.s.shape)
        if dm0 is None:
            # Distribute the molecular charge over valence electrons,
            # starting all atomic multipoles at zero.
            pop = m.populations(m.s.new_zeros(shape))
            return (pop[0]*(self.charge/self.basis.refs.sum()),
                    *(torch.zeros_like(x) for x in pop[1:]))
        dm = np.asarray(dm0)
        if dm.shape != shape or np.iscomplexobj(dm) or not np.isfinite(dm).all():
            raise ValueError('invalid initial GFN density')
        return m.populations(m.value(dm))

    def kernel(self, dm0=None):
        """Converge valence occupations and all density-dependent interactions."""
        self.converged, self.e_tot = False, None
        self._kt = _KB*_positive('temperature', self.temperature)
        cycles = _integer('max_cycle', self.max_cycle, 1)
        tol = _positive('conv_tol', self.conv_tol)
        self._setup()
        self._options = self._configuration()
        m = self._model
        val, vec = torch.linalg.eigh(m.s)
        if float(val[0]) < 1.e-8:
            raise ValueError('GFN overlap is nearly singular')
        ortho = vec*val.rsqrt()
        self.initial_energy = None
        self._iterate(self._initial(dm0), ortho, tol, cycles)
        if dm0 is None and self.resolve_degeneracy:
            trial = self._frontier_trial()
            if trial is not None:
                self.initial_energy = self.e_tot
                first_cycles = self.cycles
                if m.gost is not None and self.spin_polarized:
                    from ._gfn_gostshyp import relax
                    trial, steps = relax(self, trial)
                    first_cycles += steps
                self.e_tot = None
                self._iterate(m.populations(trial), ortho, tol, cycles)
                self.cycles += first_cycles
                if self.e_tot >= self.initial_energy - 1.e-12:
                    raise RuntimeError('unstable degenerate occupations, supply a symmetry-broken dm0')
        self.converged = True
        return self.e_tot

    def _iterate(self, start, ortho, tol, cycles):
        m = self._model
        x, mixer = _vec(start), _Mixer()
        for self.cycles in range(1, cycles+1):
            # Rare-earth fluorides can enter a large-amplitude limit
            # cycle. Restart from the same seed with shorter history,
            # keeping the user's total iteration budget.
            if self.cycles == 1+max(100, cycles//2) and self.residual > .01:
                x, mixer = _vec(start), _Mixer(size=5)
            fock = m.fock(_split(x, start))
            eps, c, occ, spin_dm = self._solve(fock, ortho)
            dm = spin_dm if self.spin_polarized else spin_dm.sum(0)
            pop = m.populations(dm)
            residual = _vec(pop)-x
            self.residual = float(torch.max(torch.abs(residual)))
            if self.residual < tol:
                break
            if not np.isfinite(self.residual):
                raise RuntimeError('nonfinite GFN residual')
            if (m.gost is not None and self.spin_polarized and 4 <= self.cycles <= 10
                    and self.residual < 1.e-4 and bool(((occ > .01) & (occ < .99)).any())):
                from ._gfn_gostshyp import polish
                candidate = polish(self, eps, c, occ, spin_dm, m.fock(pop)-fock)
                if candidate is not None:
                    x, mixer = _vec(m.populations(candidate)), _Mixer()
                    continue
            x = mixer.update(x, residual)
        else:
            raise RuntimeError(f'GFN{self.gfn} SCF did not converge after {cycles} cycles '
                               f'(residual {self.residual:.3g})')

        f = self._numpy(occ)
        terms = {k: float(v) for k, v in m.energy(dm).items()}
        terms['entropy'] = _thermal(f, self._kt)
        if m.gost is not None:
            # Publish the converged surface moments using the common AO
            # pressure interface. Trial Fock evaluations keep no SCF history.
            self.with_pressure.kernel(self._numpy(dm))
        elif self.gostshyp == 0.:
            terms['gostshyp'] = 0.
        self.components = terms
        self.e_tot = sum(terms.values())
        if not np.isfinite(self.e_tot):
            raise RuntimeError('nonfinite native GFN energy')
        self.mo_coeff = self._numpy(c)
        self.mo_energy = self._numpy(eps)
        self.occupations = f
        self.mo_occ = f.copy() if self.spin_polarized else f.sum(0)
        self.charges = self._numpy(_sum_by(pop[0], m.at, m.n))
        spin = ((spin_dm[0]-spin_dm[1])*m.s).sum(1)
        self.spins = self._numpy(_sum_by(spin, m.ao, m.n))
        self._dm, self._spin_dm = dm, spin_dm
        self._weighted = _density(c, occ*eps).sum(0)
        self._fock = fock

    def _frontier_trial(self):
        """Try a finite transfer within a degenerate frontier manifold."""
        from scipy.optimize import minimize_scalar

        m = self._model
        eps = np.broadcast_to(self.mo_energy, self.occupations.shape)
        best, density = self.e_tot, None
        # Discrete pressure points can split the pi pair slightly. Only try
        # a transfer within 0.1% of kT and accept an actual energy decrease.
        gap = 1.e-7
        if m.gost is not None and self.spin_polarized:
            gap = max(gap, .001*self._kt)
        for s, n in enumerate(self.nelec):
            if not 0 < n < self.basis.nao or eps[s, n]-eps[s, n-1] > gap:
                continue
            f = self.occupations
            if min(f[s, n], 1-f[s, n-1]) < 1.e-4:
                continue
            # The twofold OH pi subspace admits one transfer. For a
            # larger group also test one orbital against the rest. A
            # finite-amplitude minimum may precede a sign change in
            # the local Hessian, for example in triplet O.
            group = np.flatnonzero(abs(eps[s]-eps[s, n-1]) <= gap)
            splits = {1, len(group)-1, n-group[0]}
            coeff = m.value(self.mo_coeff)

            def transfer(u, direction):
                occ = f.copy()
                occ[s, group] += u*direction
                d = _density(coeff, m.value(occ))
                if not self.spin_polarized:
                    d = d.sum(0)
                return float(sum(m.energy(d).values()))+_thermal(occ, self._kt), d

            for k in sorted(splits):
                step = min(k*(1-f[s, group[:k]]).min(),
                           (len(group)-k)*f[s, group[k:]].min())
                direction = np.empty(len(group))
                direction[:k] = 1/k
                direction[k:] = -1/(len(group)-k)
                result = minimize_scalar(lambda u: transfer(u, direction)[0],
                                         bounds=(0., step), method='bounded',
                                         options={'xatol': 1.e-7})
                if result.success and result.fun < best-1.e-11:
                    best, density = transfer(result.x, direction)
        return density

    def run(self, dm0=None):
        self.kernel(dm0)
        return self

    def _configuration(self):
        pressure = self._pressure_model()
        return (self.gfn, self.temperature, self.spin_polarized, self.expansion, self.device,
                self.model, self.solvent, self.state, self.gostshyp is None, self.pv is None,
                None if pressure is None else pressure._parameters(),
                None if self.with_pressure is None else self.with_pressure._parameters())

    def _check(self):
        if not self.converged:
            raise RuntimeError('a converged GFN calculation is required')
        if self.params != self._parameters or self._options != self._configuration():
            raise RuntimeError('model changed, rerun GFN SCF')
        z, xyz, q, spin = _molecule(self.mol)
        if (not np.array_equal(z, self.z) or not np.array_equal(xyz, self.xyz)
                or q != self.charge or spin != self.spin):
            raise RuntimeError('molecule changed, rerun GFN SCF')

    def make_rdm1(self, *, spin_resolved=None):
        self._check()
        if spin_resolved is None:
            spin_resolved = self.spin_polarized
        return self._numpy(self._spin_dm if spin_resolved else self._spin_dm.sum(0))

    def get_fock(self):
        self._check()
        return self._numpy(self._fock)

    def stability(self, nroots=1, **options):
        """Real, spin-conserving finite-temperature stability analysis."""
        from .gfn_stability import stability
        return stability(self, nroots, **options)

    def minimum(self, dm0=None, **options):
        """Return a checked local minimum, preserving this calculation."""
        from .gfn_stability import minimum
        return minimum(self, dm0, **options)

    def fod(self):
        """Fractional-occupation weighted AO density in the xTB convention.

        For spGFN return the alpha and beta matrices. For a common Fock
        matrix return the total, including the singly occupied orbitals.
        Contract each matrix with the overlap to obtain its electron count.
        """
        self._check()
        f = self.mo_occ
        if self.spin_polarized:
            idx = np.arange(f.shape[-1]) < np.array(self.nelec)[:, None]
            weight = np.where(idx, 1-f, f)
        else:
            weight = np.where(np.arange(len(f)) < self.nelec[0], 2-f, f)
        c = self.mo_coeff
        return (c*weight[..., None, :])@c.swapaxes(-1, -2)

    def dipole(self):
        """Molecular dipole about the coordinate origin, in e Bohr."""
        self._check()
        mu = self.charges@self.xyz
        if self.gfn == 2:
            mu += self._numpy(self._model.populations(self._dm)[1].sum(0))
        else:
            pos = (self.xyz-self.basis.center)[self.basis.ao_atom]
            dip = self.basis.moments(1)[1]-pos.T[:, :, None]*self.get_ovlp()
            mu -= np.einsum('xij,ij->x', dip, self.make_rdm1(spin_resolved=False))
        return mu

    @torch.enable_grad()
    def gradient(self):
        """Analytic derivative of e_tot, including the AO metric term."""
        self._check()
        m = Model(self.basis, self.z, self.xyz, self.gfn, self._parameters, self.device,
                  spin_polarized=self.spin_polarized, solvent=self.solvent, state=self.state,
                  model=self.model, pressure=self.with_pressure, deriv=True)
        return m.gradient(self._dm, self._weighted)
