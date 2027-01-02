"""Transitions and SOMF from contracted FIC-MRCI and FIC-DDCI3 wavefunctions."""

from math import prod
from numbers import Real

import numpy as np

from electrolites import caspt2_gpu as C
from electrolites import fic_mrci_transitions as ci
from electrolites import mrpt2_spin as spin
from electrolites import mrpt2_sym as M
from electrolites._mrpt2_density import _align, _rotate_external
from electrolites._mrpt2_interaction import _states, _table
from electrolites.nonorthogonal import _same_basis

__all__ = ['transition', 'state_interaction']


def _dims(r):
    d = r._space.data.dims
    return dict(c=r.nfrozen+d['c'], a=d['a'], v=d['v'])


def _check(roots, max_memory, interaction, validate=ci._validate_ci):
    if not roots:
        raise ValueError('at least one FIC result is required')
    if (isinstance(max_memory, bool) or not isinstance(max_memory, Real)
            or not np.isfinite(max_memory) or max_memory <= 0.):
        raise ValueError('max_memory must be positive and finite')
    first = roots[0]
    validate(first, None)
    xp = first._space.data.xp
    dims = _dims(first)
    n, a = sum(dims.values()), dims['a']
    m, nd, size = len(roots), 0, 0
    for r in roots:
        validate(r, first if interaction else None)
        data = r._space.data
        if data.xp is not xp:
            raise ValueError('use a common FIC backend')
        if (sum(ci._counts(r)) != first._mol.nelectron or not _same_basis(first._mol, r._mol)
                or _dims(r) != dims or first.mo_coeff.shape != r.mo_coeff.shape):
            raise ValueError('the geometry, AO basis, electron count and orbital spaces must match')
        if not np.isfinite(r.e_tot) or not 0. < r.c0 <= 1.:
            raise ValueError('finite energies and normalized FIC coefficients are required')
        nd = max(nd, data.string._right(()).size)
        na, nb = ci._counts(r)
        size += 1+abs(na-nb)
    raw = sum(prod(C._shape(k, dims)) for k in M.PATTERNS)
    words = 32*n*n+(m+6)*raw+20*nd*a**4+8*a**8+m*nd
    if interaction:
        words += 32*size*size+12*m*m*n*n
        if m > 1:
            words += 5*(n-first.nfrozen)**4
    if 8.e-6*words >= max_memory:
        raise MemoryError('contracted FIC transition workspace exceeds max_memory')
    return dims


def _column(first, r, dims, s, interaction):
    data, xp = r._space.data, r._space.data.xp
    c, a = dims['c'], dims['a']
    v, ne = data.string._right(()), data.string.sp.nelec
    if not np.isclose(np.vdot(v, v), 1., atol=1.e-9, rtol=0.):
        raise ValueError('normalized CAS reference vectors are required')
    if interaction:
        spin._highest_vector(v, a, ne)
        if first is not r:
            ci._common_hamiltonian(first, r, first.mo_coeff.T @ s @ r.mo_coeff)
    ref, trans = _align(first.mo_coeff, r.mo_coeff, v, ne, c, a, r.nfrozen, s,
                        same=first is r)
    raw = r._space.expand(r._x)
    _rotate_external(xp, trans, raw)
    norm = float(xp.vdot(r._x, r._x))
    if not np.isclose((1.+norm)*r.c0, 1., atol=1.e-9, rtol=0.):
        raise ArithmeticError('FIC coefficients disagree with reference weight')
    return spin._Column(ref, tuple(ne), raw, norm)


def transition(bra, ket, *, max_memory=2000.):
    """Normalized one-body spin blocks with a common orbital partition.

    Accepts FIC-MRCI and FIC-DDCI3, including nonorthogonal pairs.
    The inactive, active and virtual spaces must coincide separately.
    Use fic_mrci_transitions.transition for small systems with mixed
    orbital partitions. max_memory estimates extra workspace in MB.
    """
    return _transition(bra, ket, max_memory, ci._validate_ci)


def _transition(bra, ket, max_memory, validate):
    dims = _check((bra, ket), max_memory, False, validate)
    s = bra._mol.intor_symmetric('int1e_ovlp')
    a = _column(bra, bra, dims, s, False)
    b = a if bra is ket else _column(bra, ket, dims, s, False)
    ov, blocks = spin._checked_pair(dims, bra._space.data.xp, a, b, 'full')
    return ci.Transition(ov, .5*(a.ne[0]-a.ne[1]), .5*(b.ne[0]-b.ne[1]),
                         blocks, bra.mo_coeff.copy(), bra._mol)


def state_interaction(results, somf_ao, *, davidson=False, shifts=None, max_memory=2000.):
    """Spin-orbit and field matrices for orthonormal highest-weight roots.

    Pass a sequence using one CI model and a common Hamiltonian.
    davidson=True adds the MRCI +Q correction to each energy diagonal.
    shifts applies additional independent shifts in hartree.
    """
    roots = tuple(results)
    dims = _check(roots, max_memory, True)
    first = roots[0]
    if not isinstance(davidson, (bool, np.bool_)):
        raise ValueError('davidson must be boolean')
    if davidson and first.method != 'mrci':
        raise ValueError('the Davidson correction requires MRCI')
    label = first.method+('+Q' if davidson else '')
    energies = [r.e_tot+(r.e_davidson if davidson else 0.) for r in roots]
    out = _interaction(roots, dims, energies, label, somf_ao, shifts)
    out.metadata.update(diagonal=label, davidson=bool(davidson))
    return out


def _interaction(roots, dims, energies, label, somf_ao, shifts):
    first = roots[0]
    s = first._mol.intor_symmetric('int1e_ovlp')
    cols = [_column(first, p, dims, s, True) for p in roots]
    table = _table(cols, dims, first._space.data.xp, 'full')
    states = _states(energies, [ci._counts(r) for r in roots], label, table)
    out = ci._interaction(states, first.mo_coeff, first._mol, label, somf_ao, shifts)
    out.metadata.update(all_electron_vectors=False, contracted_spin_tensors=True)
    return out
