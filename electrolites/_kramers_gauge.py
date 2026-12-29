"""Ordered electron-pair term of the Breit–Pauli nuclear gauge operator.

Spatial matrices have nuclear rows and spin columns. The returned spin
operator excludes the magnetic constants common to the one-electron term.
See docs/M5_KRAMERS_GAUGE.md for conventions and the closed-shell reduction.
"""

from functools import lru_cache
from math import comb
from numbers import Integral

import numpy as np
from pyscf.dft.LebedevGrid import LEBEDEV_NGRID
from pyscf.gto.mole import NUC_MOD_OF, NUC_POINT

from ._population import host
from .epr_response import _gauge_blocks
from .isc.soc import SpinState
from .qdpt import _cross_spin, _spin
from .spin_spin import _creation


def _field(mol, points, mo, xp, opt):
    """Positive Coulomb field of each orbital product at the given points."""
    if xp is np:
        # Integrate the gradient by parts onto the two basis functions.
        d = -mol.intor('int1e_grids_ip', comp=3, grids=points)
        v = mo.T @ (d @ mo)
        return v + v.swapaxes(-1, -2)
    from gpu4pyscf.gto.int3c1e_ip import int1e_grids_ip2
    # GPU4PySCF 1.8.1 returns the positive field (-d/dR of the potential)
    # for uncontracted ip2 blocks in pinned host memory. The displaced
    # potential test fixes this sign independently of its documentation.
    d = xp.asarray(int1e_grids_ip2(mol, points, intopt=opt))
    return mo.T @ (d @ mo)


def _spatial(mol, atom, active, core, grid, xp, block_size):
    """Normal-ordered core part and packed active integrals, before spin recoupling."""
    n = active.shape[1]
    mo = xp.asarray(np.hstack((active, core)))
    p, q = xp.tril_indices(n)
    pairs = xp.zeros((3, 3, len(p), len(p)))
    closed = xp.zeros((3, 3, n, n))
    opt = None
    if xp is not np:
        from gpu4pyscf.gto.int3c1e import VHFOpt
        opt = VHFOpt(mol)
        opt.build(1.e-14, aosym=False)

    for points, f, _ in _gauge_blocks(mol, atom, np.zeros(mol.natm), grid, block_size):
        # f[g,m] = w_g (r_g - R_K)_m / |r_g - R_K|^3
        f = xp.asarray(f)
        phi = xp.asarray(mol.eval_gto('GTOval', points)) @ mo
        e = _field(mol, points, mo, xp, opt)
        a, c = phi[:, :n], phi[:, n:]
        prod = a[:, p]*a[:, q]
        ea = e[:, :, :n, :n]
        ep = ea[:, :, p, q]
        for m in range(3):
            pairs[:, m] += (prod*f[:, m:m+1]).T @ ep
        if c.shape[1]:
            # Direct and exchange contractions with one spatial core
            # projector. No inactive four-index tensor is required.
            rho = (c*c).sum(axis=1)
            field = e[:, :, n:, n:].trace(axis1=2, axis2=3)
            exchange = (e[:, :, :n, n:] @ c[:, :, None])[..., 0]
            for m in range(3):
                af = a*f[:, m:m+1]
                direct = af.T @ (field[:, :, None]*a)
                other = (rho*f[:, m]) @ ea.reshape(3, len(a), n*n)
                k = af.T @ exchange
                closed[:, m] += 2*direct + 4*other.reshape(3, n, n) - 3*(k+k.swapaxes(1, 2))

    # Move the spin of electron 2 onto electron 1 by relabeling the ordered
    # pair. The outer products have the electron-field index first.
    pairs += 2*pairs.swapaxes(2, 3)
    closed = .5*(closed + closed.swapaxes(2, 3))
    for t in (pairs, closed):
        # The electronic field has the opposite sign to a positive charge.
        t[xp.arange(3), xp.arange(3)] -= t.trace(axis1=0, axis2=1)
    return host(closed), pairs


def _remove(state, spin, spectator, counts, ia, ib, create):
    """<residue| a_(r,spectator) a_(p,spin) |state> in (p,r) order.

    Read the CI backwards, creating the spectator first. A beta creation
    crosses all alpha electrons present at that step in PySCF's convention.
    """
    indices = [ia, ib]
    ne = list(counts)
    phase = 1
    p = np.arange(state.norb)
    for s, orb in ((spectator, p[None, :, None]), (spin, p[:, None, None])):
        indices[s], sign = create(ne[s])[:, indices[s], orb]
        phase = phase*sign
        if s and ne[0] % 2:
            phase = -phase
        ne[s] += 1
    c = phase*state.highest[tuple(indices)]
    return c.reshape(state.norb**2, -1)


def _active(states, packed, xp, tile_bytes):
    """Spin-resolved transition 2-RDM contraction in tiles of N-2 strings."""
    n = states[0].norb
    cuts = np.cumsum([0] + [int(2*st.s+1) for st in states])
    out = np.zeros((3, cuts[-1], cuts[-1]), complex)
    if sum(states[0].nelec) < 2:
        return out
    groups = {}
    for i, st in enumerate(states):
        for spin, spectator in np.ndindex(2, 2):
            beta = spin+spectator
            counts = st.nelec[0]-2+beta, st.nelec[1]-beta
            if min(counts) >= 0:
                groups.setdefault(counts, []).append((i, spin, spectator))

    # The left and right residual vectors have orbital indices (p,r)
    # and (q,s). Unpack in this order once, outside the string loop.
    p, q = xp.tril_indices(n)
    address = xp.empty((n, n), dtype=int)
    address[p, q] = address[q, p] = xp.arange(len(p))
    w = packed[:, :, address[:, None, :, None], address[None, :, None, :]]
    dtype = np.result_type(*(st.highest.dtype for st in states))
    w = xp.ascontiguousarray(w.reshape(9, n**4), dtype=dtype)
    create = lru_cache(None)(lambda ne: _creation(n, ne))
    reduced = xp.zeros((len(states), len(states), 9), dtype=dtype)
    for counts, members in groups.items():
        # Highest weights give Sz for equal S and S+ for S_bra = S_ket+1.
        links = []
        for a, (i, s, spectator) in enumerate(members):
            for b, (j, t, k) in enumerate(members):
                if spectator != k:
                    continue
                if s == t and i >= j and states[i].s > 0:
                    links.append((i, j, a, b, (1-2*s)/(2*states[i].s)))
                elif s == 0 and t == 1:
                    links.append((i, j, a, b, 1.))
        if not links:
            continue
        nb = comb(n, counts[1])
        size = comb(n, counts[0])*nb
        step = max(1, tile_bytes // (16*n*n*(len(members)+5)))
        for start in range(0, size, step):
            ia, ib = np.divmod(np.arange(start, min(size, start+step)), nb)
            x = [xp.asarray(_remove(states[i], s, t, counts, ia, ib, create))
                 for i, s, t in members]
            for i, j, a, b, factor in links:
                pair_dm = x[a].conj() @ x[b].T
                reduced[i, j] += factor*(w @ pair_dm.ravel())

    xyz = host(reduced).reshape(len(states), len(states), 3, 3)
    for i, a in enumerate(states):
        for j, b in enumerate(states):
            if a.s == b.s and i >= j and a.s > 0:
                block = np.einsum('lm,mij->lij', xyz[i, j], _spin(a.s))
            elif a.s == b.s + 1:
                block = np.array([-1j*_cross_spin(b.s, x) for x in xyz[i, j]])
            else:
                continue
            si, sj = slice(*cuts[i:i+2]), slice(*cuts[j:j+2])
            out[:, si, sj] = block
            if i != j:
                out[:, sj, si] = block.conj().transpose(0, 2, 1)
    if not np.allclose(out, out.conj().swapaxes(1, 2), atol=1e-10, rtol=1e-11):
        raise ValueError('non-Hermitian two-electron gauge operator')
    return out


def _validate(interaction, atom, grid, backend):
    mol = interaction.mol
    if mol is None or interaction.active is None:
        raise ValueError('the interaction has no orbital information')
    if (hasattr(mol, 'lattice_vectors') or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or mol.omega or np.any(mol._atm[:, NUC_MOD_OF] != NUC_POINT)):
        raise NotImplementedError('requires a molecular all-electron Coulomb Hamiltonian with point nuclei')
    if not isinstance(atom, Integral) or isinstance(atom, bool) or not 0 <= atom < mol.natm:
        raise ValueError('invalid probe atom')
    if backend not in ('cpu', 'gpu'):
        raise ValueError("gauge backend must be 'cpu' or 'gpu'")
    if (not isinstance(grid, (list, tuple)) or len(grid) != 2
            or any(not isinstance(i, Integral) or isinstance(i, bool) or i < 1 for i in grid)
            or grid[1] not in LEBEDEV_NGRID):
        raise ValueError('use a positive radial count and a valid Lebedev size')
    if not all(isinstance(st, SpinState) for st in interaction.states):
        raise NotImplementedError('supply CAS/RAS SpinState roots with highest-weight CI vectors')
    state = interaction.states[0]
    active = np.asarray(interaction.active)
    core = np.empty((mol.nao, 0)) if interaction.core is None else np.asarray(interaction.core)
    if (active.shape != (mol.nao, state.norb) or core.ndim != 2 or core.shape[0] != mol.nao
            or 2*core.shape[1]+sum(state.nelec) != mol.nelectron):
        raise ValueError('provide every active and doubly occupied core orbital')
    c = np.hstack((core, active))
    if (np.iscomplexobj(c) or not np.isfinite(c).all()
            or not np.allclose(c.T @ mol.intor_symmetric('int1e_ovlp') @ c,
                               np.eye(c.shape[1]), atol=1.e-7, rtol=0)):
        raise ValueError('expected common real S-orthonormal orbitals')
    return active, core


def operator(interaction, atom, grid, backend):
    """Field matrices with no magnetic constants, in the unmixed spin basis."""
    from .kramers import spin_operator
    mol = interaction.mol
    active, core = _validate(interaction, atom, grid, backend)
    if mol.nelectron < 2:
        return np.zeros_like(interaction.spin)
    xp = np
    if backend == 'gpu':
        import cupy as xp
    budget = int(mol.max_memory*1e6)
    n = active.shape[1]
    if 9*n**4*24 > budget:
        raise MemoryError('two-electron gauge operator exceeds mol.max_memory')
    block = max(1, min(20000, min(128 << 20, budget//3) // (96*mol.nao**2)))
    closed, packed = _spatial(mol, atom, active, core, grid, xp, block)
    spin = _active(interaction.states, packed, xp, min(32 << 20, budget//4))
    if core.shape[1]:
        spin += spin_operator(interaction, closed)
    return spin
