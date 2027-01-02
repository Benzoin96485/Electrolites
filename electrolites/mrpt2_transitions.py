"""Small-system transition moments of normalized CASPT2 and FIC/SC-NEVPT2 states."""

from types import SimpleNamespace

import numpy as np
from pyscf import fci

from electrolites import caspt2_gpu as C
from electrolites import fic_nevpt_relax as det
from electrolites._population import host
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
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_ref import embed_ci
from electrolites.nevpt2_density import _sc_amplitudes

__all__ = ['Transition', 'transition', 'state_interaction']


def _model(pt, sc):
    if type(pt) is C.CASPT2:
        return (pt.coupled, pt.shift, pt.imag_shift, pt.ipea, pt.ipea_basis,
                pt.ipea_density, pt.canonical_active, pt._lindep())
    return pt.core_orbitals, pt.sc_thresh if sc else pt._lindep()


def _validate(pt, first, sc, *, ensemble_fock=False):
    if type(pt) not in (C.CASPT2, FICNEVPT2):
        raise ValueError('use single-state CASPT2 or FICNEVPT2 results with full CAS vectors')
    if sc and type(pt) is not FICNEVPT2:
        raise ValueError("kind='sc' requires FICNEVPT2 results")
    if not pt.converged or pt._transition_settings() != getattr(pt, '_transition_input', None):
        raise ValueError('run and converge kernel() with the current settings first')
    if (pt.fock_dm_ao is not None) != ensemble_fock:
        if ensemble_fock:
            raise ValueError('expected rotated multistate Fock density')
        raise ValueError('transitions require the state-specific Fock density')
    if type(pt) is FICNEVPT2 and pt.coupled:
        raise ValueError('NEVPT2 has no interclass coupling, use coupled=False')
    if first is not None and type(first) is type(pt) and _model(first, sc) != _model(pt, sc):
        raise ValueError('state interaction requires common PT2 model settings')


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


def _vector(pt, numbers, u, sc):
    """Apply each raw E_pq E_rs excitation to the embedded CAS reference."""
    xp, dims = pt.xp, pt._data.dims
    ref, embed, ne = _reference(pt)
    links = det._excitations(sum(dims.values()), ne)
    shapes = {name: C._shape(name, dims) for name in pt._V}
    space = SimpleNamespace(data=pt._data, shapes=shapes)
    psi = xp.asarray(ref.ravel()).copy()
    # Only the primal amplitudes enter the state, including for shifted
    # energy functionals. The multiplier belongs to an energy derivative.
    if sc:
        terms = _sc_amplitudes(pt)
    elif pt.coupled:
        terms = zip(pt._subs, _amplitudes(pt, adjoint=False)[0])
    else:
        terms = zip(pt._subs, pt.amplitudes)
    norm = 1.
    for sub, a in terms:
        if not sub.rank:
            continue
        local = next(s for s in C._subcases(sub.cls, dims['a'], dims['c'], dims['v'])
                     if s.name == sub.name)
        raw, indices = det._raw_map(links, embed, det._patterns(space, local))
        images = (raw @ pt.ci.ravel()).reshape(sub.next, sub.m, indices.shape[1])
        coeff = (sub.W @ a).T
        psi[xp.asarray(indices)] += (coeff[:, None, :] @ xp.asarray(images))[:, 0, :]
        norm += float(xp.vdot(a, a))
    det._check_close(xp.vdot(psi, psi), norm, 'PT2 first-order norm')
    return _restore(xp, psi/np.sqrt(norm), numbers, pt.nfrozen, u)


def _vectors(results, max_memory, *, interaction=False, sc=False, validate=_validate):
    if not results:
        raise ValueError('at least one PT2 result is required')
    if not np.isfinite(max_memory) or max_memory <= 0.:
        raise ValueError('max_memory must be positive and finite')
    first = results[0]
    for pt in results:
        validate(pt, first if interaction else None, sc)
        if type(first) is not type(pt):
            raise ValueError('transitions require results of the same PT2 method')
        if pt._h_ranges is not None:
            raise ValueError("set h_class='store' and rerun kernel() for transitions")
        if sc:
            energy = pt.e_tot_sc
            amplitudes, subs = pt._vt_sc, pt._subs_sc
        else:
            energy = pt.e_tot
            amplitudes, subs = pt.amplitudes, pt._subs
        if (not np.isfinite(energy) or not np.isfinite(pt.norm)
                or amplitudes is None or len(amplitudes) != len(subs)):
            raise ValueError('finite PT2 energies and complete amplitudes are required')
    orbitals = [(pt.mol, pt.mo_coeff, pt.xp) for pt in results]
    numbers = [tuple(pt.mc.ncore+k for k in pt.nelecas) for pt in results]
    rotations, available = _frames(orbitals, numbers, max_memory, interaction)
    for pt in results:
        extra = 0.
        if interaction and pt._data.L is not None:
            fit = pt._data.L.gdf
            rank = (fit.df if pt.xp is np else fit).get_naoaux()
            extra = 8.e-6*4*pt.mol.nao**2*rank
        if extra >= available:
            raise MemoryError('RI Hamiltonian comparison exceeds max_memory')
        _check_memory(pt, available-extra, task='PT2 transition')
    if interaction and len(results) > 1:
        f, h = first.nfrozen, _hamiltonian(first)
        for pt, u in zip(results[1:], rotations[1:]):
            if pt.nfrozen != f or np.max(abs(u[:f, f:]), initial=0.) > 1.e-9:
                raise ValueError('state interaction requires a common frozen subspace')
            _check_integrals(u[f:, f:], h, _hamiltonian(pt))
    states = []
    for pt, ne, u in zip(results, numbers, rotations):
        ci = states[0][0] if states and pt is first else _vector(pt, ne, u, sc)
        states.append((ci, ne))
    return states


def _spin_orbit(results, vectors, somf_ao, shifts, method, label, sc=False):
    from electrolites.isc.soc import SpinState

    first = results[0]
    c = first.mo_coeff
    states = [SpinState(.5*(na-nb), host(ci), (na, nb), c.shape[1],
                        energy=pt.e_tot_sc if sc else pt.e_tot, label=f'{label} {i}')
              for i, (pt, (ci, (na, nb))) in enumerate(zip(results, vectors))]
    out = _interaction(states, c, first.mol, method, somf_ao, shifts)
    out.metadata.update(wavefunction_order=1, diagonal=method)
    return out


def _strong(kind):
    if kind not in ('fic', 'sc'):
        raise ValueError("kind must be 'fic' or 'sc'")
    return kind == 'sc'


def transition(bra, ket, *, kind='fic', max_memory=2000.):
    """One-body elements in the normalized reference plus first-order states.

    Use two single-state CASPT2 or two FICNEVPT2 results. For the latter
    kind='sc' selects the strongly contracted state on both sides.
    """
    (left, na), (right, nb) = _vectors((bra, ket), max_memory, sc=_strong(kind))
    return _elements(left, na, right, nb, bra.xp, bra.mo_coeff, bra.mol)


def state_interaction(results, somf_ao, *, kind='fic', shifts=None, max_memory=2000.):
    """SOC between orthogonal highest-weight states, with PT2 energy diagonals.

    Use a common Hamiltonian and contraction. The supplied three real
    antisymmetric AO SOMF matrices must include the prefactor in hartree.
    Optional additive shifts (hartree) change only the diagonal. See
    docs/M5_MRPT2_TRANSITIONS.md.
    """
    results = tuple(results)
    sc = _strong(kind)
    vectors = _vectors(results, max_memory, interaction=True, sc=sc)
    first = results[0]
    label = 'CASPT2' if type(first) is C.CASPT2 else ('SC-NEVPT2' if sc else 'FIC-NEVPT2')
    out = _spin_orbit(results, vectors, somf_ao, shifts, label.lower(), label, sc)
    out.metadata.update(kind=kind)
    if type(first) is C.CASPT2:
        out.metadata.update(coupled=first.coupled, shift=first.shift, imag_shift=first.imag_shift,
                            ipea=first.ipea, ipea_basis=first.ipea_basis)
    return out
