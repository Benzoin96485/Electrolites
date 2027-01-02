"""Densities, dipole moments and nuclear gradients of closed-shell DLPNO-CCSD(T)
in an equilibrium continuum.

    r = dlpno_pcm.kernel(mf, 'pte', E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10)
    p = dlpno_pcm_grad.kernel(r, gradient=True)
    p.dipole, p.dm, p.dm_unrelaxed, p.gradient

The local amplitudes, pair spaces and their adjoints are those of the
gas-phase gradient (dlpno/adjoint.py). This module adds the reaction field to
the orbital response, the field of the singles to the amplitude graph and the
derivatives of the cavity. See docs/M5_DLPNO_PCM_GRAD.md.
"""
from dataclasses import dataclass
from types import MethodType

import numpy as np
from pyscf import scf

from . import dlpno_pcm
from .cc_pcm import _continuum_gradient
from .dlpno import reverse as ad
from .dlpno.adjoint import host
from .dlpno.local import _ri_provider
from .dlpno.local_blocks import BlockAdjointDLPNO
from .dlpno.local_integrals import orbital_pullback
from .dlpno.orbital_adjoint import contract_orbital_densities, orbital_densities
from .dlpno.orbital_response import validate_reference
from .dlpno.ref_rhf import RefDLPNO

__all__ = ['Properties', 'kernel']


def _sym(x):
    return .5*(x+x.T)


# ------------------------------------------------- singles field on the graph
class _GraphCoupling(dlpno_pcm.Coupling):
    """Differentiable singles field.

    Extra leaves: the coefficients C_lmo and C_pao, a potential dv (zero) whose
    cotangent is the density that multiplies B[s], and an occupied-virtual
    operator w (zero), which the local Fock blocks do not contain.
    """

    def __init__(self, state, field, scale, leaves):
        self.field, self.scale, self.leaves = field, scale, leaves
        self.open, self.somo = False, None
        self.pair, self.pao, self.spaces = state.pl.ij, state.pao, (state.X,)
        self.xp = state.xp

    def density(self, t1):
        cl, p, rows = self.leaves['lmo'], self.leaves['pao'], []
        for i, t in enumerate(t1):
            cols, c = self.space(self.pair[i, i], 0)
            rows.append((p[:, cols] @ (c @ t))[None])
        d = 2.*cl @ ad.concatenate(rows)
        return .5*(d+d.T)

    def potential(self, d):
        def linear(x):
            return self.xp.asarray(host(self.field.linear(self.field.xp.asarray(host(x)))))

        # the linear reaction field map is self-adjoint
        v = ad.operation(linear(d.v), [d], lambda bar: (linear(bar),))
        return v+self.leaves['dv']

    def blocks(self, t1):
        cl, p, w = (self.leaves[k] for k in ('lmo', 'pao', 'w'))
        if not self.scale:
            n, m = w.shape
            return self.xp.zeros((n, n)), w, self.xp.zeros((m, m))
        v = self.scale*self.potential(self.density(t1))
        vo, vp = v @ cl, v @ p
        return cl.T @ vo, cl.T @ vp+w, p.T @ vp

    def energy(self, t1):
        d = self.density(t1)
        return .5*np.sum(self.potential(d)*d)


class _Adjoint(BlockAdjointDLPNO):
    """Energy graph of one scheme. The correlation energy includes the field term."""

    def __init__(self, base, field, scheme, **kwargs):
        super().__init__(base, **kwargs)
        # The adjoint needs residuals below 1e-8, tighter than the energy defaults.
        for key, value in (('E_CONVERGENCE', 1e-10), ('R_CONVERGENCE', 1e-9)):
            self.opt[key] = min(self.opt[key], value)
        self.opt['MAXITER'] = max(self.opt['MAXITER'], 200)
        self._field, (self._scale, self._explicit) = field, dlpno_pcm.SCHEMES[scheme]
        orb = getattr(base, '_orbital_reference', base.orb)
        nao, n, m = len(orb.C_lmo), self.n, orb.C_pao.shape[1]
        self._extra = {k: ad.Variable(self.xp.asarray(x)) for k, x in dict(
            lmo=host(orb.C_lmo), pao=host(orb.C_pao), dv=np.zeros((nao, nao)),
            w=np.zeros((n, m))).items()}
        plain = self._t1_fock

        def dressed(self):
            plain()
            w = _GraphCoupling(self, self._field, self._scale, self._extra)
            dlpno_pcm.add_potential(self, w, w.blocks(self.T1))
        self._t1_fock = MethodType(dressed, self)

    def _primal_state(self):
        extra = self.__dict__.pop('_extra')
        try:
            state = super()._primal_state()
        finally:
            self._extra = extra
        if self._scale:
            def dressed(state):
                RefDLPNO._t1_fock(state)
                w = dlpno_pcm.Coupling(state, self._field, self._scale)
                dlpno_pcm.add_potential(state, w, w.blocks(state.T1))
            state._t1_fock = MethodType(dressed, state)
        return state

    def correlation(self):
        e = self.kernel()
        self._singles = host(_GraphCoupling(self, self._field, 0., self._extra).density(self.T1))
        if self._explicit:
            e = e+_GraphCoupling(self, self._field, self._scale, self._extra).energy(self.T1)
        return e


# ------------------------------------------------------------------ driver
@dataclass
class Properties:
    """Derivatives of the free energy of one scheme, as host arrays.

    dm: relaxed spin-summed AO density, including the reference. dm_unrelaxed:
    the same at fixed orbitals (None with triples). Dipoles in e bohr, with the
    nuclei, without the apparent charges. gradient in Eh/bohr, shape (natm, 3).
    """
    scheme: str
    e_tot: float
    dm: np.ndarray
    dipole: np.ndarray
    dm_unrelaxed: np.ndarray
    dipole_unrelaxed: np.ndarray
    gradient: np.ndarray
    components: dict
    diagnostics: dict


def _dipole(mol, dm):
    return scf.hf.dip_moment(mol, dm, unit='AU', verbose=0)


def _check(result):
    if not isinstance(result, dlpno_pcm.Result):
        raise TypeError('expected the result of dlpno_pcm.kernel')
    solver = result.solver
    if hasattr(solver, 'so'):
        raise NotImplementedError('solvated DLPNO derivatives are limited to closed shells')
    mf = validate_reference(solver, solvent=True)
    if mf.mol.has_ecp():
        raise NotImplementedError('solvated DLPNO derivatives with ECPs are not validated')
    if getattr(mf, 'reaction_field', None) is None:
        raise ValueError('the solver has no reaction field')
    return mf


def kernel(result, *, gradient=False, backend='numpy', ri_backend='cpu', response_backend='cpu',
           energy_tolerance=2e-8):
    """Relaxed density and dipole, and the gradient on request, of a dlpno_pcm result.

    result: closed-shell Result of dlpno_pcm.kernel, any scheme, with or without
    triples. The amplitudes are converged again to a residual of 1e-9.
    backend: 'numpy' or 'cupy' for the amplitude adjoint. ri_backend and
    response_backend: 'cpu' or 'gpu' for the three-center integrals and for the
    Coulomb and exchange terms of the orbital response.
    """
    mf, solver = _check(result), result.solver
    if response_backend not in ('cpu', 'gpu'):
        raise ValueError("response_backend must be 'cpu' or 'gpu'")
    field, mol = mf.reaction_field, mf.mol
    provider = _ri_provider(solver, ri_backend, lmo_cut=0., pao_cut=0.)
    provider.validate_energy_support()
    state = _Adjoint(solver, field, result.scheme, inputs=provider, backend=backend)
    energy = state.correlation()
    error = float(host(energy))-result.e_corr
    if not abs(error) < energy_tolerance:
        raise RuntimeError(f'replayed correlation energy differs by {error:.3e} Eh: '
                           'tighten E_CONVERGENCE and R_CONVERGENCE')
    singles, extra = state._singles, state._extra
    statistics = provider.statistics()['blocks']
    bars = state._density_sweep(energy, {**state.leaves, **extra}, release_graph=True,
                                release_inputs=True)
    extra = {k: bars.pop(k) for k in extra}
    diagnostics = dict(state.diagnostics, energy_error=error)
    provider.release_leaves(statistics=statistics)
    del state, energy
    sources, force = provider.pullback(bars, nuclear=gradient)
    if np.any(extra['lmo']) or np.any(extra['pao']):
        zero = {k: np.zeros_like(x) for k, x in provider.orbital_sources.items()}
        more = orbital_pullback(solver, dict(lmo=extra['lmo'], pao=extra['pao']), zero)
        sources = {k: x+more[k] for k, x in sources.items()}
    provider.clear_cache()

    reference = None
    if response_backend == 'gpu':
        from .dlpno.gpu_response import GPUReferenceBackend
        reference = GPUReferenceBackend(solver)

    def potential(d):
        """Response of the Fock matrix, with the reaction field."""
        v = np.asarray(mf.get_veff(mol, d)) if reference is None else reference.potential(d)
        return v+host(field.linear(field.xp.asarray(d)))

    relaxed, diagnostics['orbitals'] = orbital_densities(solver, sources, fock=potential)
    dm0 = np.asarray(mf.make_rdm1())
    p = _sym(relaxed['f'])
    dm = dm0+p
    unrelaxed = None
    if not solver.triples:
        orb = getattr(solver, '_orbital_reference', solver.orb)
        unrelaxed = dm0+_sym(sources['f']+host(orb.C_lmo) @ extra['w'] @ host(orb.C_pao).T)+singles
    diagnostics['electron_error'] = float(np.sum(dm*mf.get_ovlp()))-mol.nelectron
    if not abs(diagnostics['electron_error']) < 1e-7:
        raise RuntimeError('the relaxed density changes the number of electrons')
    components, de = {}, None
    if gradient:
        scheme = dlpno_pcm.SCHEMES[result.scheme]
        jk_force = None
        if reference is not None:
            reference.prepare_force_contractions()
            jk_force = reference.quadratic_force
        components = dict(
            # the orbital energies contain the field, the integral derivatives do not
            hf=(mf.nuc_grad_method().kernel() if reference is None else reference.hf_gradient()),
            local_ri=force, orbital=contract_orbital_densities(solver, relaxed, jk_force=jk_force),
            continuum=_continuum_gradient(field, dm0, p, singles,
                                          _sym(extra['dv']) if any(scheme) else None))
        de = sum(components.values())
        if not np.isfinite(de).all():
            raise FloatingPointError('nonfinite gradient')
    return Properties(result.scheme, result.e_tot, dm, _dipole(mol, dm), unrelaxed,
                      None if unrelaxed is None else _dipole(mol, unrelaxed), de, components,
                      diagnostics)
