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
from ._gfn_sites import PointCharges
from .xtb import _integer, _positive, _molecule, _KB, _solvation, _STATIC_SURFACE_KEYS


def _vector(name, value, size=3):
    a = np.asarray(value, dtype=object)
    if (a.shape != (size,) or any(isinstance(v, bool) or not isinstance(v, Real)
                              or not np.isfinite(float(v)) for v in a)):
        raise ValueError(f'{name} must be a finite real {size}-vector')
    return tuple(map(float, a))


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
    For MOIST models use model='moist-cpcm' or a related name,
    solvent='water' or a dielectric constant and optional moist_options.
    See docs/M6_GFN_MOIST.md and docs/M6_GFN_SLIC.md.
    A uniform field in atomic units couples to the solute about a
    fixed field_origin in bohr (default the Cartesian origin).
    The optional qfield couples to XX, YY, ZZ, XY, XZ, YZ products
    about the same origin, each once. See docs/M6_GFN_ELECTRIC.md
    and docs/M6_GFN_QFIELD.md.
    Use point_charges=PointCharges(coords, charges) for fixed external
    sites in bohr. See docs/M6_GFN_POINT_CHARGES.md.
    """

    def __init__(self, mol, gfn=2, *, parameters=None, layout='dxtb', device='cpu',
                 temperature=300., max_cycle=250, conv_tol=1.e-10,
                 spin_polarized=False, resolve_degeneracy=True, expansion='separate',
                 solvent=None, state='gsolv', model=None, pv=None, gostshyp=None,
                 pressure_options=None, moist_options=None, field=None, field_origin=None,
                 qfield=None, point_charges=None):
        self.mol = mol
        self.gfn = _integer('gfn', gfn, 1, 2)
        self.model = 'alpb' if solvent is not None and model is None else model
        self.solvent, self.state = solvent, state
        self.pv, self.gostshyp = pv, gostshyp
        self.pressure_options = deepcopy(pressure_options)
        self.moist_options = deepcopy(moist_options)
        self.field, self.field_origin, self.qfield = field, field_origin, qfield
        self.point_charges = point_charges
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

    def _surface_models(self, *, electronic=False):
        pressure = self.pv is not None or self.gostshyp is not None
        moist = self.model is not None and self.model.startswith('moist-')
        if not pressure and self.pressure_options is not None:
            raise ValueError('pressure_options require pv or gostshyp in GPa')
        if not moist and self.moist_options is not None:
            raise ValueError('moist_options require a native GFN MOIST model')
        if not pressure and not moist:
            return None, None
        if pressure and self.model is not None and not moist:
            raise ValueError('GFN pressure requires a reference without ALPB or xTB COSMO')
        for name, p in (('pv', self.pv), ('gostshyp', self.gostshyp)):
            if p is not None and (isinstance(p, bool) or not isinstance(p, Real)):
                raise ValueError(f'{name} must be a finite, non-negative pressure in GPa')
        from .moist_radii import RadiiSet
        from .pressure import Pressure
        common = _STATIC_SURFACE_KEYS
        material = {'point_potential', 'kappa', 'ionic_strength', 'temperature',
                    'eps_inf', 'refractive_index', 'correlation_length', 'nle_source',
                    'slic', 'phi_static', 'newton_tol', 'newton_maxiter'}
        extra = {'suppress_negative'} if self.gostshyp is not None else set()
        opts = {}
        for label, values, allowed in (('pressure_options', self.pressure_options, common | extra),
                                       ('moist_options', self.moist_options, common | material)):
            if values is None:
                continue
            if not isinstance(values, Mapping) or set(values)-allowed:
                raise ValueError(f'use a mapping of supported static cavity options for {label}')
            if opts.keys() & values.keys():
                raise ValueError('specify shared pressure and MOIST cavity options only once')
            opts.update(values)
        cavity = opts.pop('cavity', 'DROP')
        if not isinstance(cavity, str) or cavity.upper() not in ('DROP', 'CFC-DROP', 'ISWIG'):
            raise ValueError('GFN supports static DROP, CFC-DROP and ISWIG cavities')
        cavity = cavity.upper()
        opts.setdefault('radii_table', RadiiSet())
        opts.setdefault('lebedev_order', 21)
        if cavity != 'ISWIG':
            opts.update(scheme='ORCA7')
            opts.setdefault('wleb_prune', 2)
        elif 'blend' in opts:
            raise ValueError('blend is specific to SvdW-DROP')
        mol = self.mol
        if electronic and (moist or self.gostshyp is not None):
            # Put AO contractions and the cavity in the same input frame.
            mol = self.basis.mol.set_geom_(self.xyz, unit='bohr', symmetry=False, inplace=False)
            mol.max_memory = self.mol.max_memory
        load = medium = None
        if pressure:
            settings = {k: v for k, v in opts.items() if k not in material}
            load = Pressure(mol, pv=self.pv or 0., gostshyp=self.gostshyp or 0.,
                            surface_discretization_method=cavity, **settings)
        if moist:
            from ._gfn_moist import ValenceContinuum
            opts.pop('suppress_negative', None)
            medium = ValenceContinuum(mol, self.basis, self.model, self.solvent,
                                      dict(opts, cavity=cavity))
        return load, medium

    def _field_options(self):
        f = None if self.field is None else _vector('field', self.field)
        o = (0., 0., 0.) if self.field_origin is None else _vector('field_origin', self.field_origin)
        q = None if self.qfield is None else _vector('qfield', self.qfield, 6)
        return f, o, q

    def _embedding(self):
        if self.point_charges is not None:
            if not isinstance(self.point_charges, PointCharges):
                raise ValueError('use a PointCharges object for point_charges')
            if (self.model not in (None, 'alpb', 'xtb-cosmo')
                    or self.pv is not None or self.gostshyp is not None):
                raise ValueError('GFN point charges support gas, ALPB and xTB COSMO')
        return self.point_charges

    def _setup(self):
        self._embedding()
        self.field, self.field_origin, self.qfield = self._field_options()
        self.solvent, state = _solvation('native', self.gfn, self.model, self.solvent, self.state)
        self.state = state or 'gsolv'
        self.z, self.xyz, self.charge, self.spin = _molecule(self.mol)
        self._parameters = read_parameters(self.gfn, self.params)
        self.basis = Basis(self.z, self.xyz, self.charge, self.spin,
                           self._parameters['element'], self.expansion)
        self.nelec = self.basis.nelec
        self.with_pressure, self.with_solvent = self._surface_models(electronic=True)
        self.__dict__.pop('_model', None)

    @cached_property
    def _model(self):
        field, origin, qfield = self._field_options()
        return Model(self.basis, self.z, self.xyz, self.gfn, self._parameters, self.device,
                     spin_polarized=self.spin_polarized, solvent=self.solvent, state=self.state,
                     model=self.model, pressure=self.with_pressure, medium=self.with_solvent,
                     field=field, field_origin=origin, qfield=qfield,
                     point_charges=self.point_charges)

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
            fraction = self.charge/self.basis.refs.sum()
            start = [pop[0]*fraction, *(torch.zeros_like(x) for x in pop[1:])]
            if m.moist is not None:
                # Keep the starting AO monopoles consistent with the trial
                # shell charges so the first ESP includes both charges.
                ref = self.basis.refs/(2*self.basis.ang+1)
                start[-2 if self.spin_polarized else -1] = torch.diag(
                    m.value((1.-fraction)*ref[self.basis.shell]))
            return tuple(start)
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
            steps = 0
            if m.full_density and self.spin_polarized:
                # A nonlinear interface can leave a negative mode even
                # outside the near-degenerate frontier transfer window.
                nonlinear = m.moist is not None and m.moist.interface is not None
                partial = np.any((self.occupations > .01) & (self.occupations < .99))
                if trial is not None or (nonlinear and partial):
                    from ._gfn_surface import relax
                    trial, steps = relax(self, trial)
            if trial is not None:
                self.initial_energy = self.e_tot
                first_cycles = self.cycles+steps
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
            if (m.full_density and self.spin_polarized and 4 <= self.cycles <= 10
                    and self.residual < 1.e-4 and bool(((occ > .01) & (occ < .99)).any())):
                from ._gfn_surface import polish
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
        if m.moist is not None:
            self.with_solvent.kernel(self._numpy(dm))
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
        # A discrete surface can split the frontier pi pair slightly.
        # Use a small thermal window and require an actual energy decrease.
        gap = 1.e-7
        if m.full_density and self.spin_polarized:
            gap = max(gap, (.01 if m.moist is not None else .001)*self._kt)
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
        pressure, medium = self._surface_models()
        return (self.gfn, self.temperature, self.spin_polarized, self.expansion, self.device,
                self.model, self.solvent, self.state, self.gostshyp is None, self.pv is None,
                self._field_options(), self._embedding(),
                None if medium is None else medium.signature(),
                None if self.with_solvent is None else self.with_solvent.signature(),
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

    def _fod_weights(self):
        f = self.mo_occ
        if self.spin_polarized:
            idx = np.arange(f.shape[-1]) < np.array(self.nelec)[:, None]
            return np.where(idx, 1-f, f)
        return np.where(np.arange(len(f)) < self.nelec[0], 2-f, f)

    def fod(self):
        """Fractional-occupation weighted AO density in the xTB convention.

        For spGFN return the alpha and beta matrices. For a common Fock
        matrix return the total, including the singly occupied orbitals.
        Contract each matrix with the overlap to obtain its electron count.
        """
        self._check()
        c = self.mo_coeff
        return (c*self._fod_weights()[..., None, :])@c.swapaxes(-1, -2)

    def fod_analysis(self):
        """Valence FOD populations and the ORCA XTBFOD charge column."""
        from .gfn_fod import analyze
        return analyze(self)

    def thermal_response(self, **options):
        """Analytic response to electronic temperature at fixed spin numbers."""
        from .gfn_fod import thermal_response
        return thermal_response(self, **options)

    def density_grid(self, coords, field='density', **options):
        """Evaluate an electronic or FOD field at points in bohr."""
        from .gfn_grid import evaluate
        return evaluate(self, coords, field, **options)

    def cube(self, outfile, field='density', **options):
        """Write and return the valence field on a rectangular cube grid."""
        from .gfn_grid import cube
        return cube(self, outfile, field, **options)

    def point_charge_properties(self):
        """Embedding energy and derivatives by position, charge and hardness."""
        from .gfn_point_charges import properties
        return properties(self)

    def point_charge_gradient(self):
        """Analytic site gradient of the free energy in Eh/bohr."""
        return self.point_charge_properties().gradient

    def point_charge_response(self, **options):
        """Relaxed response to changes in site positions, charges or hardness."""
        from .gfn_point_charges import response
        return response(self, **options)

    def moments(self, origin=None):
        """Valence dipole and raw and traceless quadrupoles at a fixed point in bohr."""
        from .gfn_electric import moments
        return moments(self, origin=origin)

    def electric_response(self, **options):
        """Static fixed-spin response in au, including QField with quadrupole=True."""
        from .gfn_electric import response
        return response(self, **options)

    def hyperpolarizability(self, **options):
        """Static first hyperpolarizability d alpha[i,j] / d F[k] in au."""
        from .gfn_hyper import analyze
        return analyze(self, **options).beta

    def ir_response(self, **options):
        """Analytic Cartesian solute dipole derivatives, in electrons."""
        from .gfn_ir import analyze
        return analyze(self, **options)

    def ir_spectrum(self, hessian=None, **options):
        """Project IR intensities on supplied or numerical harmonic modes."""
        from .gfn_ir import vibrational
        return vibrational(self, hessian, **options)

    def raman_response(self, **options):
        """Analytic Cartesian derivatives of the static solute polarizability."""
        from .gfn_raman import analyze
        return analyze(self, **options)

    def raman_spectrum(self, hessian=None, **options):
        """Project static Raman tensors on supplied or numerical harmonic modes."""
        from .gfn_raman import vibrational
        return vibrational(self, hessian, **options)

    def dipole(self, origin=None):
        """Dipole in e bohr about field_origin or a specified point in bohr."""
        self._check()
        mu = self.charges@self.xyz
        if self.gfn == 2:
            mu += self._numpy(self._model.populations(self._dm)[1].sum(0))
        else:
            pos = (self.xyz-self.basis.center)[self.basis.ao_atom]
            dip = self.basis.moments(1)[1]-pos.T[:, :, None]*self.get_ovlp()
            mu -= np.einsum('xij,ij->x', dip, self.make_rdm1(spin_resolved=False))
        o = self._field_options()[1] if origin is None else _vector('origin', origin)
        return mu-self.charge*np.asarray(o)

    @torch.enable_grad()
    def gradient(self):
        """Analytic derivative of e_tot, including the AO metric term."""
        self._check()
        field, origin, qfield = self._field_options()
        m = Model(self.basis, self.z, self.xyz, self.gfn, self._parameters, self.device,
                  spin_polarized=self.spin_polarized, solvent=self.solvent, state=self.state,
                  model=self.model, pressure=self.with_pressure, medium=self.with_solvent,
                  field=field, field_origin=origin, qfield=qfield,
                  point_charges=self.point_charges, deriv=True)
        return m.gradient(self._dm, self._weighted)
