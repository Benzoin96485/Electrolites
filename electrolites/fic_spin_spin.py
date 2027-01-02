"""Dipolar spin-spin coupling from correlated active strings and raw excitations."""

from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import comb, sqrt
from time import perf_counter

import numpy as np
from pyscf.data import nist

from electrolites import caspt2_gpu as C
from electrolites import fic_mrci_spin as ci
from electrolites import fic_nevpt_spin as pt
from electrolites import fic_nevpt_transitions as det
from electrolites import mrpt2_spin as spin
from electrolites import mrpt2_sym as M
from electrolites import spin_spin as ssc
from electrolites._population import host
from electrolites.fic_mrci_transitions import _validate_ci
from electrolites.fic_nevpt import NEVPTResult

__all__ = ['state_interaction']


def _indices(p, tag):
    return [] if p == '0' else C._free(p, tag)


@lru_cache(maxsize=None)
def _patterns(p, q):
    """O_p^dagger R_xy R_zw O_q with R = create alpha, remove beta."""
    b = [] if p == '0' else M.class_pattern(p, 'b')[0]
    k = [] if q == '0' else M.class_pattern(q, 'k')[0]
    left = [sp for _, sp in _indices(p, 'b')]
    right = [sp for _, sp in _indices(q, 'k')]
    out = []
    for axes in product('cav', repeat=4):
        create, remove = axes[::2], axes[1::2]
        # The two spin raises have no mutual contraction. Every core
        # creation needs a hole on the right and every removal one on
        # the left. The virtual conditions are the reverse.
        h = left.count('c')-remove.count('c')
        v = left.count('v')-create.count('v')
        if (h < 0 or v < 0 or h != right.count('c')-create.count('c')
                or v != right.count('v')-remove.count('v')):
            continue
        rows = list(zip('xyzw', axes))
        ops = [('R', *rows[:2]), ('R', *rows[2:])]
        terms = M.simplify(M.matrix_element(b, ops, k))
        if terms:
            out.append((rows, terms))
    return out


def _lower(col, dims, steps):
    """Lower only the CAS reference. Spatial excitation operators commute with S-."""
    ci0, ne = col.ci, col.ne
    two_s = ne[0]-ne[1]
    for k in range(steps):
        flip, ne = spin._spin_action(ci0, dims['a'], ne, -1)
        ci0 = np.trace(flip, axis1=0, axis2=1)/sqrt((two_s-k)*(k+1))
        ci0 *= (-1)**dims['c']
    if not np.isclose(np.vdot(ci0, ci0), 1., atol=1.e-8, rtol=0.):
        raise ArithmeticError('inconsistent lowered spin vector')
    return replace(col, ci=ci0, ne=ne)


def _pair(dims, xp, bra, ket):
    """<bra|R_pq R_rs|ket> in the full MO frame, prior to normalization."""
    data = spin._TensorData(dims, xp, bra, ket, double_raise=True)
    n = sum(dims.values())
    out = xp.zeros((n,)*4)
    b, k = {'0': None, **bra.amps}, {'0': None, **ket.amps}
    for p, q in product(b, k):
        args = []
        if p != '0':
            args.append((_indices(p, 'b'), b[p]))
        if q != '0':
            args.append((_indices(q, 'k'), k[q]))
        for rows, terms in _patterns(p, q):
            if any(not dims[label] for _, label in rows):
                continue
            slices = tuple(slice(data.off[label], data.off[label]+dims[label])
                           for _, label in rows)
            M.contract_terms(terms, rows, data, args, out[slices])
    return host(out)


def _matrix(cols, dims, xp, integrals, same_spin):
    """Reconstruct every spin projection from the +2 component and angular factors."""
    n = sum(dims.values())
    p, r = np.tril_indices(n, -1)
    g = ssc._pair_integrals(integrals, p, r)
    spins = [.5*(a.ne[0]-a.ne[1]) for a in cols]
    cuts = np.cumsum([0]+[int(2*s+1) for s in spins])
    out = np.zeros((cuts[-1], cuts[-1]), complex)
    for i, t in enumerate(spins):
        for j, s in enumerate(spins):
            if s > t or (s == t and j > i) or t+s < 2 or t-s > 2 or (same_spin and t != s):
                continue
            steps = int(2+s-t)
            bra, ket = cols[i], _lower(cols[j], dims, steps)
            d = _pair(dims, xp, bra, ket)
            # R_pq R_rs = a^+_pa a^+_ra a_sb a_qb. Restrict both
            # antisymmetric pairs to descending spatial indices.
            reduced = d[p[:, None], p, r[:, None], r]
            u = ssc._angular(t, s)
            norm = sqrt((1.+bra.norm)*(1.+ket.norm))
            z = .5*np.einsum('apq,pq->a', g, reduced)/(norm*u[4, 0, steps])
            block = np.einsum('a,aij->ij', z, u)
            si, sj = slice(cuts[i], cuts[i+1]), slice(cuts[j], cuts[j+1])
            out[si, sj] = block
            if i != j:
                out[sj, si] = block.conj().T
    if not np.isfinite(out).all() or not np.allclose(out, out.conj().T, atol=1.e-12, rtol=0.):
        raise ArithmeticError('non-Hermitian contracted spin-spin matrix')
    return out


def _workspace(dims, ne, nroots):
    """Additional double-precision words for the rank-two operator."""
    n, a = sum(dims.values()), dims['a']
    # Lowered spin sectors can be much larger than the highest weights.
    nd = comb(a, ne//2)*comb(a, (ne+1)//2)
    return (48*n**4 + 12*nroots*nroots*n*n + 12*nd*a**6
            + 4*a**10 + 8*a**8)


def _combine(so, cols, dims, xp, backend, coupling, g_factor):
    start = perf_counter()
    v = ssc.integrals(so.mol, so.active, backend=backend, g_factor=g_factor)
    middle = perf_counter()
    matrix = _matrix(cols, dims, xp, v, coupling == 'same_spin')
    h = so.hamiltonian + matrix
    levels, u = np.linalg.eigh(h)
    info = dict(so.metadata, contracted_spin_spin=True, ssc_backend=backend,
                ssc_coupling=coupling, ssc_g_factor=float(g_factor),
                ssc_integrals_s=middle-start, ssc_interaction_s=perf_counter()-middle)
    return replace(so, ssc=matrix, hamiltonian=h, vectors=u, relative_energies=levels,
                   metadata=info)


def state_interaction(results, somf_ao, *, shifts=None, davidson=False, coupling='same_spin',
                      backend='cpu', g_factor=nist.G_ELECTRON, max_memory=2000.):
    """SOMF and the dipolar two-electron interaction between orthogonal FIC states.

    Supply converged FIC-MRCI, FIC-DDCI3 or FIC-NEVPT highest-weight
    roots sharing a Hamiltonian and orbital subspaces. The array backend
    follows the solvers. backend selects the spatial dipolar integrals.
    Use coupling='full' to also include transitions between different
    spins. davidson=True applies only to MRCI energies. max_memory
    estimates additional tensor workspace in MB.
    """
    roots = tuple(results)
    if coupling not in ('same_spin', 'full'):
        raise ValueError("coupling must be 'same_spin' or 'full'")
    if not isinstance(davidson, (bool, np.bool_)):
        raise ValueError('davidson must be boolean')
    perturbative = bool(roots) and isinstance(roots[0], NEVPTResult)
    if perturbative and davidson:
        raise ValueError('the Davidson correction requires MRCI')
    validate = det._validate if perturbative else _validate_ci
    dims = ci._check(roots, max_memory, True, validate)
    first = roots[0]
    ne = sum(first._space.data.string.sp.nelec)
    available = max_memory-8.e-6*_workspace(dims, ne, len(roots))
    if available <= 0.:
        raise MemoryError('contracted spin-spin workspace exceeds max_memory')
    options = dict(shifts=shifts, max_memory=available)
    if perturbative:
        so = pt.state_interaction(roots, somf_ao, **options)
    else:
        so = ci.state_interaction(roots, somf_ao, davidson=davidson, **options)
    s = first._mol.intor_symmetric('int1e_ovlp')
    cols = [ci._column(first, r, dims, s, False) for r in roots]
    return _combine(so, cols, dims, first._space.data.xp, backend, coupling, g_factor)
