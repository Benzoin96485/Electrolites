"""Normalized reference-plus-first-order CASPT2-K matrix elements on small systems."""

from types import SimpleNamespace

import numpy as np
from pyscf import fci

from electrolites import caspt2_gpu as C
from electrolites import fic_nevpt_relax as det
from electrolites._population import host
from electrolites.caspt2k import CASPT2K
from electrolites.caspt2k_casci import _check_memory
from electrolites.caspt2k_response import _amplitudes
from electrolites.fic_mrci_transitions import (
    Transition,
    _check_integrals,
    _elements,
    _frames,
    _interaction,
    _restore,
)
from electrolites.mrpt2_ref import embed_ci

__all__ = ['Transition', 'transition', 'state_interaction']


def _validate(pt, first):
    if not isinstance(pt, CASPT2K):
        raise ValueError('use CASPT2-K results')
    if not pt.converged or pt._response_settings() != pt._solved_settings:
        raise ValueError('run and converge kernel() with the current settings first')
    if pt._h_ranges is not None:
        raise ValueError("set h_class='store' and rerun kernel() for transitions")
    if (not np.isfinite(pt.e_tot) or not np.isfinite(pt.norm)
            or len(pt.amplitudes) != len(pt._subs)):
        raise ValueError('finite CASPT2-K energies and complete amplitudes are required')
    if first is not None:
        settings = ('coupled', 'shift', 'imag_shift', 'treg', 'active_basis', 'canonical_active')
        if any(getattr(first, key) != getattr(pt, key) for key in settings):
            raise ValueError('state interaction requires common CASPT2-K model settings')


def _reference(pt):
    d = pt._data.dims
    n, nc, na = sum(d.values()), d['c'], d['a']
    idx = np.arange(1, pt.ci.size+1).reshape(pt.ci.shape)
    ids, ne = embed_ci(idx, nc, na, pt.nelecas, n)
    addr = np.flatnonzero(ids)
    embed = addr[np.argsort(ids.ravel()[addr])]
    ref = np.zeros(ids.shape)
    ref.ravel()[embed] = pt.ci.ravel()
    return ref, embed, ne


def _hamiltonian(pt):
    """Recover the energy constant even for two differently rotated references."""
    ref, _, ne = _reference(pt)
    h = host(pt._data.tensors['h1'])
    n = len(h)
    if pt._data.L is None:
        g = host(pt._data.eri)
    else:
        c = pt.mo_coeff[:, pt.nfrozen:]
        factors = pt._data.L.gdf.lmo(c, c).reshape(n*n, -1)
        g = host(factors @ factors.T).reshape((n,)*4)
    offset = pt.e_ref-fci.direct_spin1.energy(h, g, ref, n, ne)
    return h, g, offset


def _vector(pt, numbers, u):
    """Apply each raw E_pq E_rs excitation to the embedded CAS reference."""
    xp, dims = pt.xp, pt._data.dims
    ref, embed, ne = _reference(pt)
    links = det._excitations(sum(dims.values()), ne)
    shapes = {name: C._shape(name, dims) for name in pt._V}
    space = SimpleNamespace(data=pt._data, shapes=shapes)
    psi = xp.asarray(ref.ravel()).copy()
    # Only the primal amplitudes enter the state, including for shifted
    # energy functionals. The multiplier belongs to an energy derivative.
    amplitudes = _amplitudes(pt, adjoint=False)[0]
    norm = 1.
    for sub, a in zip(pt._subs, amplitudes):
        if not sub.rank:
            continue
        local = next(s for s in C._subcases(sub.cls, dims['a'], dims['c'], dims['v'])
                     if s.name == sub.name)
        raw, indices = det._raw_map(links, embed, det._patterns(space, local))
        images = (raw @ pt.ci.ravel()).reshape(sub.next, sub.m, indices.shape[1])
        coeff = (sub.W @ a).T
        psi[xp.asarray(indices)] += (coeff[:, None, :] @ xp.asarray(images))[:, 0, :]
        norm += float(xp.vdot(a, a))
    det._check_close(xp.vdot(psi, psi), norm, 'CASPT2-K first-order norm')
    return _restore(xp, psi/np.sqrt(norm), numbers, pt.nfrozen, u)


def _vectors(results, max_memory, *, interaction=False):
    if not results:
        raise ValueError('at least one CASPT2-K result is required')
    if not np.isfinite(max_memory) or max_memory <= 0.:
        raise ValueError('max_memory must be positive and finite')
    first = results[0]
    for pt in results:
        _validate(pt, first if interaction else None)
    orbitals = [(pt.mol, pt.mo_coeff, pt.xp) for pt in results]
    numbers = [tuple(pt.mc.ncore+k for k in pt.nelecas) for pt in results]
    rotations, available = _frames(orbitals, numbers, max_memory, interaction)
    for pt in results:
        extra = 0.
        if interaction and pt._data.L is not None:
            fit = pt._data.L.gdf
            rank = (fit.df if pt.xp is np else fit).get_naoaux()
            extra = 8.e-6*4*pt.mol.nao**2*rank
        _check_memory(pt, available-extra)
    if interaction and len(results) > 1:
        f, h = first.nfrozen, _hamiltonian(first)
        for pt, u in zip(results[1:], rotations[1:]):
            if pt.nfrozen != f or np.max(abs(u[:f, f:]), initial=0.) > 1.e-9:
                raise ValueError('state interaction requires a common frozen subspace')
            _check_integrals(u[f:, f:], h, _hamiltonian(pt))
    states = []
    for pt, ne, u in zip(results, numbers, rotations):
        ci = states[0][0] if states and pt is first else _vector(pt, ne, u)
        states.append((ci, ne))
    return states


def transition(bra, ket, *, max_memory=2000.):
    """Raw one-body elements between normalized CASPT2-K states, including frozen pairs."""
    (left, na), (right, nb) = _vectors((bra, ket), max_memory)
    return _elements(left, na, right, nb, bra.xp, bra.mo_coeff, bra.mol)


def state_interaction(results, somf_ao, *, shifts=None, max_memory=2000.):
    """QDPT using CASPT2-K energy diagonals and normalized first-order states.

    Supply orthogonal, highest-weight roots from a common Hamiltonian and
    model. SOMF integrals are three real antisymmetric matrices in the AO
    basis in hartree. Optional additive diagonal energy shifts are distinct
    from the real or imaginary shifts used to solve the first-order equations.
    See docs/M5_CASPT2K_TRANSITIONS.md.
    """
    from electrolites.isc.soc import SpinState

    results = tuple(results)
    vectors = _vectors(results, max_memory, interaction=True)
    first = results[0]
    c = first.mo_coeff
    states = [SpinState(.5*(na-nb), host(ci), (na, nb), c.shape[1], energy=pt.e_tot,
                        label=f'CASPT2-K {i}')
              for i, (pt, (ci, (na, nb))) in enumerate(zip(results, vectors))]
    out = _interaction(states, c, first.mol, 'caspt2k', somf_ao, shifts)
    out.metadata.update(coupled=first.coupled, shift=first.shift, imag_shift=first.imag_shift,
                        treg=first.treg, active_basis=first.active_basis,
                        wavefunction_order=1, diagonal='caspt2k')
    return out
