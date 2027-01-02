"""Relaxed one-electron fields for fragment MP2, CCSD and triples.

Use kernel(parent) for the total density. Select a pair or triple,
optionally restricted to one energy term. The derivative includes all
continuous changes at fixed discrete selections. No displaced Hamiltonian
is evaluated by this module.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.data.nist import AU2DEBYE

from .dlpno.adjoint import AdjointDLPNO, host
from .dlpno.fragment_response import FragmentObjective, check_terms
from .dlpno.orbital_adjoint import orbital_densities
from .dlpno.orbital_response import validate_reference

__all__ = ['FieldResponse', 'kernel', 'FieldHessian', 'hessian', 'nuclear_hessian', 'infrared']


def _real(value, name):
    a = host(value)
    if a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be real and finite')
    return np.asarray(a, dtype=float)


@dataclass
class FieldResponse:
    """One energy derivative in the original AO basis, stored on the host.

    dm is spin summed. spin_dm holds the alpha and beta derivatives for
    the ROHF/QRO model. Only total and reference targets include nuclei.
    """
    energy: float
    dm: np.ndarray
    spin_dm: np.ndarray | None
    pair: tuple | None
    term: str
    diagnostics: dict
    _mol: object
    triple: tuple | None = None

    def contract(self, operators, *, spin=False):
        """dE/dt for h(t) = h + t V, without an explicit nuclear term.

        V is real symmetric, with trailing shape (nao, nao). spin=True
        takes separate alpha/beta potentials of shape (..., 2, nao, nao).
        """
        if spin and self.spin_dm is None:
            raise NotImplementedError('RHF response requires a common alpha/beta potential')
        dm = self.spin_dm if spin else self.dm
        ops = _real(operators, 'AO potentials')
        if ops.shape[-dm.ndim:] != dm.shape or not np.allclose(
                ops, ops.swapaxes(-1, -2), atol=1.e-12, rtol=1.e-12):
            raise ValueError(f'Expected symmetric AO matrices with trailing shape {dm.shape}')
        result = np.tensordot(ops, dm, axes=dm.ndim)
        return float(result) if result.ndim == 0 else result

    def dipole(self, origin=None, *, unit='au'):
        """Negative derivative w.r.t. a uniform electric field, origin in bohr."""
        if unit not in ('au', 'Debye'):
            raise ValueError("unit must be 'au' or 'Debye'")
        origin = np.zeros(3) if origin is None else _real(origin, 'origin')
        if origin.shape != (3,):
            raise ValueError('origin must contain three coordinates in bohr')
        mol = self._mol
        with mol.with_common_orig(origin):
            r = mol.intor_symmetric('int1e_r', comp=3)
        result = -self.contract(r)
        if self.term in ('reference', 'total'):
            result += mol.atom_charges() @ (mol.atom_coords()-origin)
        return result * (AU2DEBYE if unit == 'Debye' else 1.)


def _check_energy(actual, expected, tolerance, name):
    err = float(actual)-float(expected)
    if not np.isfinite(err) or abs(err) > tolerance:
        raise RuntimeError(f'Replayed {name} energy differs by {err:.3e} Eh. '
                           'Check the parent convergence and discrete selections')
    return err


def _closed(parent, base, level, term, fragment, backend, kind, ri_backend, tol):
    mf = validate_reference(base)
    occupied = mf.mo_occ > 0
    if not np.array_equal(occupied, np.arange(len(occupied)) < occupied.sum()):
        raise NotImplementedError('RHF field response requires occupied-first orbitals')
    if getattr(mf, 'only_dfj', False):
        raise NotImplementedError('Mixed DF-J and exact exchange response is unsupported')
    provider = None
    if kind == 'local':
        from .dlpno.local import _ri_provider
        from .dlpno.local_blocks import BlockAdjointDLPNO
        options = getattr(base, 'local_ri_options', dict(lmo_cut=0., pao_cut=0.))
        provider = _ri_provider(base, ri_backend, **options)
        provider.validate_energy_support()
        state = BlockAdjointDLPNO(base, inputs=provider, level=level, backend=backend)
    else:
        if hasattr(base, 'local_integrals'):
            raise ValueError('Local fragment energies require a local field response')
        state = AdjointDLPNO(base, level=level, backend=backend)
    selected = None
    if fragment is not None:
        if term == 'triples' or term in base.fragment_plan.triple_terms:
            from .dlpno.fragment_triples import TripleObjective
            selected = state._triple_objective = TripleObjective(base.fragment_plan, *fragment)
        else:
            selected = state._fragment_objective = FragmentObjective(base.fragment_plan, *fragment)
    corr = state.kernel()
    check_terms(state, tol)
    target = {'mp2': 'lmp2', 'ccsd': 'ccsd', 'ccsd_t': 'corr'}[level]
    diagnostics = state.diagnostics
    diagnostics['correlation_error'] = _check_energy(host(corr), base.e[target], tol, target)
    diagnostics['energy_error'] = _check_energy(float(host(corr))+mf.e_tot, parent.e['tot'],
                                                 tol, 'total')
    ref_dm = np.asarray(mf.make_rdm1())
    if term == 'reference':
        return float(mf.e_tot), ref_dm, None, diagnostics
    if selected is not None:
        corr = selected.checked_energy(state, tol)
    value = float(host(corr))
    if provider is None:
        # AO integrals and the RI metric are constant for a field. Keep
        # the coefficient sources from their transformations.
        leaves = {k: state.leaves[k] for k in ('f', 'co', 'cl', 's', 'r')}
    else:
        leaves = state.leaves
        primitive_statistics = provider.statistics()['blocks']
    bars = state._density_sweep(corr, leaves, release_graph=True, release_inputs=True)
    if provider is not None:
        provider.release_leaves(statistics=primitive_statistics)
        bars, _ = provider.pullback(bars, nuclear=False)
        diagnostics['integrals'] = provider.statistics()
        provider.clear_cache()
    relaxed, diagnostics['orbitals'] = orbital_densities(base, bars)
    field = relaxed['f']
    dm = .5*(field+field.T)
    if term == 'total':
        dm += ref_dm
        value += float(mf.e_tot)
    return value, dm, None, diagnostics


def _open(parent, base, level, term, fragment, backend, kind, ri_backend, tol):
    method = parent.nuc_grad_method(level=level, backend=backend, integral_backend=kind,
                                    ri_backend=ri_backend, energy_tolerance=tol)
    if term == 'reference':
        fragment = None, 'reference'
    triple = None
    if term == 'triples' or term in base.fragment_plan.triple_terms:
        triple, fragment = fragment, None
    _, _, response, objective = method._replay(None, fragment=fragment, triple=triple, field=True)
    # Explicit CCSD replay compares the reference and the correlation
    # against the solver. A wrapper also has its own stored total.
    _check_energy(response.e['tot'].v, base.e['tot'], tol, 'solver total')
    if parent is not base:
        singles = response.e['singles'].v if 'singles' in response.e else 0.
        _check_energy(response.e['tot'].v+singles, parent.e['tot'], tol, 'total')
    if term == 'correlation':
        objective = objective-response.e_ref
        _check_energy(objective.v, parent.e['tot']-base.e['ref'], tol, term)
    elif term == 'singles':
        objective = response.e['singles']
        _check_energy(objective.v, parent.e['singles'], tol, term)
    value = float(objective.v)
    spin_dm = response.density(objective, relaxed=True, reference=term in ('total', 'reference'))
    if response.ri is not None:
        method.diagnostics['integrals'] = response.ri.statistics()
    return value, spin_dm.sum(axis=0), spin_dm, method.diagnostics


def kernel(parent, *, pair=None, triple=None, term=None, backend='numpy', integral_backend='local',
           ri_backend=None, energy_tolerance=2.e-8):
    """Return a relaxed AO derivative of one converged fragment energy.

    Without a selector the default is 'total'. With pair or triple
    it is 'pairs' or 'triples', respectively. The latter is available
    for T0 or iterative triples and counts repeated labels.
    'pairs' sums the pair ledger, optionally selecting one unordered
    fragment pair. A named ledger term selects just that contribution.
    'triples' includes the screened and kept T0 terms along with any
    iterative correction, optionally for one unordered fragment triple.
    'correlation' also includes global open-shell MP2 'singles' if present.
    'reference' is the energy's own determinant, including nuclei.
    A parent can be a CPU solver, a device solver or the public wrapper.
    """
    if backend not in ('numpy', 'cupy') or integral_backend not in ('dense', 'local'):
        raise ValueError("Choose backend='numpy' or 'cupy' and integral_backend='dense' or 'local'")
    if ri_backend not in (None, 'cpu', 'gpu') or (ri_backend and integral_backend == 'dense'):
        raise ValueError("ri_backend='cpu' or 'gpu' requires integral_backend='local'")
    if not np.isfinite(energy_tolerance) or energy_tolerance < 0:
        raise ValueError('energy_tolerance must be finite and nonnegative')
    if not getattr(parent, 'e', {}):
        parent.kernel()
    base = getattr(parent, 'solver', parent)
    plan = getattr(base, 'fragment_plan', None)
    if plan is None:
        raise ValueError('A parent energy with fragments is required')
    if 'tot' not in parent.e or 'tot' not in base.e:
        raise RuntimeError('A completed fragment energy is required')
    level = 'mp2' if getattr(base, 'stop_after', None) == 'mp2' else 'ccsd'
    open_shell = hasattr(base, 'e_ref')
    if level == 'ccsd' and base.triples:
        if base.triples not in ('t0', 't', 't1') or not plan.triple_terms:
            raise NotImplementedError('A completed fragment triples parent is required')
        level = base.triples if open_shell else 'ccsd_t'
    if (plan.subsystem is not None
            or plan.cc_convention == 'nev_doublet'
            or getattr(base, 'cc_singles_scale', None) is not None):
        raise NotImplementedError('Expected ordinary iterative fragment MP2, CCSD or triples '
                                  'without subsystem projections or independent singles')
    if pair is not None and triple is not None:
        raise ValueError('Select either a pair or a triple')
    if term is None:
        term = 'triples' if triple is not None else 'pairs' if pair is not None else 'total'
    if not isinstance(term, str) or term not in (
            'total', 'reference', 'correlation', 'pairs', 'singles', 'triples',
            *plan.pair_terms, *plan.triple_terms):
        raise ValueError(f'Unknown fragment field term {term!r}')
    if term == 'singles' and (level != 'mp2' or 'singles' not in parent.e):
        raise ValueError('The parent has no global MP2 singles term')
    if term in ('total', 'reference', 'correlation', 'singles'):
        if pair is not None or triple is not None:
            raise ValueError(f'{term} is a whole-system contribution')
        fragment = None
    elif term == 'triples' or term in plan.triple_terms:
        if level not in ('ccsd_t', 't0', 't1', 't') or pair is not None:
            raise ValueError('A triples contribution requires triples and no pair selector')
        fragment = triple, None if term == 'triples' else term
    else:
        if triple is not None:
            raise ValueError('A pair term cannot select a fragment triple')
        fragment = pair, None if term == 'pairs' else term
    evaluate = _open if open_shell else _closed
    value, dm, spin_dm, diagnostics = evaluate(parent, base, level, term, fragment,
                                              backend, integral_backend, ri_backend,
                                              energy_tolerance)
    s = host(base.mf.get_ovlp())
    mol = base.mf.mol
    ref = term in ('total', 'reference')
    if open_shell:
        populations = np.einsum('sij,ji->s', spin_dm, s)
        expected = np.asarray(mol.nelec) if ref else np.zeros(2)
    else:
        populations = np.array([np.sum(dm*s)])
        expected = np.array([mol.nelectron if ref else 0.])
    error = populations-expected
    if not np.isfinite(value) or not np.isfinite(dm).all() or not np.isfinite(error).all():
        raise FloatingPointError('Nonfinite field response')
    if np.max(abs(error)) > 1.e-7:
        raise RuntimeError(f'Field density changes the electron count by {error}')
    diagnostics.update(level=level, electron_error=error, backend=backend,
                       integral_backend=integral_backend)
    target = diagnostics['fragments'].get('target', {})
    return FieldResponse(value, dm, spin_dm, target.get('pair'), term, diagnostics,
                         mol.copy(), target.get('triple'))


@dataclass
class FieldHessian:
    """Static energy derivatives with respect to real one-electron potentials.

    Components have the same meaning as in standalone MP2, with 'reference'
    denoting RHF or UHF. Nuclear derivatives include the nuclear energy.
    """
    gradients: dict
    components: dict
    diagnostics: list
    pair_gradients: dict | None = None
    pair_components: dict | None = None

    def pair(self, i, j):
        """Correlation derivatives of one unordered pair, excluding the reference."""
        if self.pair_components is None:
            raise ValueError('Use resolve_pairs=True with an MP2 fragment parent')
        from .dlpno.fragments import _index
        n = next(iter(self.pair_components.values())).shape[0]
        key = tuple(sorted(_index(a, n, 'fragment') for a in (i, j)))
        return FieldHessian({k: x[key] for k, x in self.pair_gradients.items()},
                            {k: x[key] for k, x in self.pair_components.items()}, self.diagnostics)

    @property
    def total(self):
        return sum(self.components.values())

    @property
    def gradient(self):
        return sum(self.gradients.values())


def hessian(parent, operators=None, *, backend='numpy', energy_tolerance=2.e-8, resolve_pairs=False):
    """Analytic d²E/dt_i dt_j for h + sum_i t_i V_i, standalone closed-shell MP2.

    Supply real symmetric matrices with shape (n, nao, nao), or one (nao, nao)
    matrix. The default uses x,y,z in bohr. The negative total Hessian then
    gives the static electric dipole polarizability in atomic units.
    Discrete selections are fixed. Each mixed entry uses a response along a
    sum of two operators, with no numerical field step. For an RHF fragment
    parent, resolve_pairs=True also solves for the amplitude curvatures
    and returns the upper-triangular fragment ledger in the first two axes.
    """
    from .dlpno._second_driver import prepare, curvature, from_directions

    base, orbitals = prepare(parent, backend, energy_tolerance, resolve_pairs=resolve_pairs)
    ops = orbitals.r if operators is None else _real(operators, 'AO potentials')
    if ops.ndim == 2:
        ops = ops[None]
    if (ops.ndim != 3 or not len(ops) or ops.shape[1:] != orbitals.s.shape
            or not np.allclose(ops, ops.swapaxes(-1, -2), atol=1.e-12, rtol=1.e-12)):
        raise ValueError('expected nonempty real symmetric AO potentials')

    def evaluate(i, j, info):
        v = ops[i] if i == j else ops[i] + ops[j]
        direction, hf, details = orbitals.field(v)
        info.update(details)
        d, h = curvature(base, orbitals, direction, backend, energy_tolerance, info,
                         resolve_pairs=resolve_pairs)
        d['reference'] = 2*float(np.trace(orbitals.co.T @ v @ orbitals.co))
        h['reference'] = hf
        return d, h

    return FieldHessian(*from_directions(len(ops), evaluate))


def nuclear_hessian(parent, directions=None, *, fields=None, backend='numpy', energy_tolerance=2.e-8,
                    resolve_pairs=False):
    """Analytic MP2 coordinate Hessian and optional mixed uniform fields.

    directions has shape (n, natm, 3), or (natm, 3) for one direction,
    in bohr per unit displacement. Default is the 3*natm Cartesian basis.
    fields assigns a simultaneous uniform electric field (a.u.) to each
    direction, with shape (n, 3). Use a zero displacement for pure fields.
    The n by n energy Hessian includes nuclear repulsion and nuclear charges.
    A nuclear/field block is minus the corresponding dipole derivative.
    For RHF fragments, resolve_pairs=True also returns each pair's derivatives.
    """
    from .dlpno._second_driver import prepare, nuclear

    n = parent.mf.mol.natm
    if directions is None:
        directions = np.eye(3*n).reshape(-1, n, 3)
    else:
        directions = _real(directions, 'displacements')
        if directions.ndim == 2:
            directions = directions[None]
        if directions.ndim != 3 or not len(directions) or directions.shape[1:] != (n, 3):
            raise ValueError('displacements must have shape (n, natm, 3)')
    if fields is None:
        fields = np.zeros((len(directions), 3))
    else:
        fields = _real(fields, 'electric fields')
        if fields.shape != (len(directions), 3):
            raise ValueError('provide one Cartesian electric field per direction')
    from .dlpno_ump2 import DLPNO_UMP2
    if isinstance(parent, DLPNO_UMP2):
        if resolve_pairs:
            raise ValueError('resolve_pairs requires an RHF fragment parent')
        from .dlpno._ump2_second import nuclear_hessian as unrestricted
        return unrestricted(parent, directions, fields, backend, energy_tolerance)
    base, orbitals = prepare(parent, backend, energy_tolerance, resolve_pairs=resolve_pairs)
    return FieldHessian(*nuclear(base, orbitals, directions, fields, backend, energy_tolerance,
                                 resolve_pairs=resolve_pairs))


def infrared(parent, *, mass=None, cutoff=0., backend='numpy', energy_tolerance=2.e-8,
             resolve_pairs=False):
    """Analytic RHF or UHF local MP2 force constants, polar tensors and IR intensities.

    The joint nuclear and uniform-field Hessian includes the nuclear dipole.
    Use a stationary geometry for a harmonic spectrum. The result also
    reports the energy gradient, dipole, polarizability and response diagnostics.
    """
    from .vibrations import ir_modes

    mol = parent.mf.mol
    n = 3*mol.natm
    basis = np.eye(n+3)
    r = nuclear_hessian(parent, basis[:, :n].reshape(-1, mol.natm, 3), fields=basis[:, n:],
                        backend=backend, energy_tolerance=energy_tolerance, resolve_pairs=resolve_pairs)
    h = r.total
    force = h[:n, :n].reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
    apt = -h[:n, n:].reshape(mol.natm, 3, 3)
    modes = ir_modes(mol, force, apt, mass=mass, cutoff=cutoff)
    return dict(hessian=force, apt=apt, gradient=r.gradient[:n].reshape(-1, 3),
                dipole=-r.gradient[n:], polarizability=-h[n:, n:], response=r, **modes)
