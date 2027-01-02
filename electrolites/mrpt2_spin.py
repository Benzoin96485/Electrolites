"""Spin-resolved PT2 transitions contracted over active operator strings."""

from dataclasses import dataclass
from functools import lru_cache
from math import prod
from numbers import Real

import numpy as np
from pyscf import fci

from electrolites import caspt2_gpu as C
from electrolites import mrpt2_sym as M
from electrolites import nevpt2_density as N
from electrolites._mrpt2_density import _data, _frame, _rotate_amplitudes
from electrolites._population import host
from electrolites._qd_density import _numerator, _overlap
from electrolites.caspt2k import CASPT2K
from electrolites.caspt2k_transitions import _validate as _validate_k
from electrolites.fic_mrci_transitions import Transition
from electrolites.isc.soc import _tdm_blocks
from electrolites.mrpt2_ref import FullSpace
from electrolites.mrpt2_transitions import _strong, _validate
from electrolites.ms_caspt2_density import _primal
from electrolites.nonorthogonal import _same_basis
from electrolites.qdpt import _cross_spin, _spin

__all__ = ['transition', 'somf_block', 'state_interaction']


@lru_cache(maxsize=None)
def _terms(p, q, s, t):
    """Reduction of O_p^dagger T_xy O_q, with a traceless spin matrix T."""
    bra = [] if p == '0' else M.class_pattern(p, 'b')[0]
    ket = [] if q == '0' else M.class_pattern(q, 'k')[0]
    return M.simplify(M.matrix_element(bra, [('T', ('x', s), ('y', t))], ket))


def _spin_action(v, n, ne, delta):
    """Apply all T_pq, either alpha-alpha minus beta-beta or a spin flip."""
    if delta:
        pairs = [(0, 1, 1.)] if delta > 0 else [(1, 0, 1.)]
    else:
        pairs = [(0, 0, 1.), (1, 1, -1.)]
    old = v.shape[:-2]
    w = v.reshape(-1, *v.shape[-2:])
    new = (ne[0]+delta, ne[1]-delta)
    out = None
    for s, t, sign in pairs:
        removed, numbers = N._ladder(w, n, ne, t, False)
        if removed is None:
            continue
        both, _ = N._ladder(removed.reshape(-1, *removed.shape[-2:]), n, numbers, s, True)
        mat = sign*both.reshape(n, n, *old, *both.shape[-2:])
        out = mat if out is None else out + mat
    if out is None:
        out = np.zeros((n, n)+v.shape)
    return out, new


@dataclass
class _Column:
    ci: np.ndarray
    ne: tuple
    amps: dict
    norm: float


class _Half:
    """Ordered one- and two-generator images of a CAS column on the host."""

    def __init__(self, state, n, delta):
        self.cache = {(): (state.ci, state.ne)}
        self.n = n
        self.delta = delta

    def __call__(self, kinds):
        if kinds not in self.cache:
            v, ne = self(kinds[1:])
            if kinds[0] in ('T', 'R'):
                out = _spin_action(v, self.n, ne, self.delta)
            else:
                sp = FullSpace(self.n, ne)
                x = np.array([[sp.apply(p, q, v) for q in range(self.n)]
                              for p in range(self.n)])
                out = x, ne
            self.cache[kinds] = out
        return self.cache[kinds]


class _TensorData:
    """Ordered active strings with one marked tensor or two spin raises."""

    def __init__(self, dims, xp, bra, ket, *, double_raise=False):
        self.dims, self.xp = dims, xp
        self.off = dict(c=0, a=dims['c'], v=dims['c']+dims['a'])
        delta = bra.ne[0]-ket.ne[0]
        self.marker, self.count = 'T', 1
        if double_raise:
            if delta != 2:
                raise ValueError('double spin raise needs a difference of two spin projections')
            self.marker, self.count, delta = 'R', 2, 1
        self.left = _Half(bra, dims['a'], -delta)
        self.right = _Half(ket, dims['a'], delta)
        self.strings = {}

    def string(self, kinds):
        if kinds not in self.strings:
            if kinds.count(self.marker) != self.count or len(kinds) > 3+self.count:
                raise ArithmeticError(f'unexpected spin string {kinds}')
            k = len(kinds)//2
            left, nl = self.left(kinds[:k][::-1])
            right, nr = self.right(kinds[k:])
            if nl != nr:
                raise ArithmeticError('inconsistent spin sectors in half strings')
            # The left acts with the adjoint, reversing the generator order
            # and swapping each creation/annihilation pair and spin pair.
            bra = left.transpose((*reversed(range(2*k)), -2, -1))
            nd = prod(bra.shape[-2:])
            m = bra.reshape(-1, nd) @ right.reshape(-1, nd).T
            self.strings[kinds] = self.xp.asarray(m.reshape((self.dims['a'],)*(2*len(kinds))))
        return self.strings[kinds]


def _pair(dims, xp, bra, ket, order):
    """Ordered blocks in a common MO basis, with all frozen pairs restored."""
    nc, a = dims['c'], dims['a']
    n = sum(dims.values())
    delta = bra.ne[0]-ket.ne[0]
    zero = np.zeros((2, 2, n, n))
    if abs(delta) > 1:
        return 0., zero
    ov = 0. if delta else float(np.vdot(bra.ci, ket.ci))
    # The explicit determinant convention groups all alpha occupations
    # before beta. Each active spin flip crosses every inactive alpha once.
    phase = (-1)**nc if delta else 1
    if order in ('reference', 'expanded'):
        act = slice(nc, nc+a)
        for (s, t), g in _tdm_blocks(bra.ci, bra.ne, ket.ci, ket.ne, a).items():
            zero[s, t, act, act] = phase*g
        for s in (0, 1):
            zero[s, s, range(nc), range(nc)] = ov
        if order == 'reference':
            return ov, zero
    linear = order == 'first'
    gram = 0.
    if not delta:
        data = _data(dims, xp, bra.ne, bra.ci, ket.ci, bra is ket, not linear)
        data.strings[()] = ov
        if not linear:
            gram = _overlap(data, bra.amps, ket.amps)
        scalar = _numerator(data, bra.amps, ket.amps, linear=linear)
        del data
    tensor = _numerator(_TensorData(dims, xp, bra, ket), bra.amps, ket.amps,
                        linear=linear, operator=_terms)
    g = np.zeros_like(zero)
    if delta:
        g[(0, 1) if delta > 0 else (1, 0)] = phase*tensor
    else:
        g[0, 0], g[1, 1] = .5*(scalar+tensor), .5*(scalar-tensor)
    if order == 'expanded':
        half_norm = .5*(bra.norm+ket.norm)
        return ov+gram-half_norm*ov, g-half_norm*zero
    scale = np.sqrt((1.+bra.norm)*(1.+ket.norm)) if order == 'full' else 1.
    return (ov+gram)/scale, g/scale


def _check(pts, order, kind, max_memory, *, interaction=False, ensemble_fock=False):
    sc = _strong(kind)
    if order not in ('reference', 'first', 'expanded', 'full'):
        raise ValueError('invalid transition order')
    if (isinstance(max_memory, bool) or not isinstance(max_memory, Real)
            or not np.isfinite(max_memory) or max_memory <= 0.):
        raise ValueError('max_memory must be positive and finite')
    if not pts:
        raise ValueError('at least one PT2 result is required')
    first = pts[0]
    for p in pts:
        if type(p) is not type(first):
            raise ValueError('a common PT2 method is required')
        if type(p) is CASPT2K:
            if sc:
                raise ValueError("kind='sc' requires FICNEVPT2 results")
            _validate_k(p, first if interaction else None, False)
        else:
            _validate(p, first if interaction else None, sc, ensemble_fock=ensemble_fock)
        if first.xp is not p.xp:
            raise ValueError('a common PT2 method and backend are required')
        if interaction:
            energy = np.asarray(p.e_tot_sc if sc else p.e_tot)
            if energy.ndim or energy.dtype.kind not in 'iuf' or not np.isfinite(energy):
                raise ValueError('state interaction requires finite PT2 energies')
        if (not _same_basis(first.mol, p.mol) or p.mo_coeff.shape != first.mo_coeff.shape
                or p.mc.ncore != first.mc.ncore or p.mc.ncas != first.mc.ncas
                or 2*p.mc.ncore+sum(p.nelecas) != first.mol.nelectron):
            raise ValueError('the geometry, AO basis, electron count and orbital spaces must match')
        if not np.isclose(np.vdot(p.ci, p.ci), 1., atol=1.e-9, rtol=0.):
            raise ValueError('expected normalized CAS vectors')
        if order == 'reference':
            continue
        if p._h_ranges is not None:
            raise ValueError("set h_class='store' and rerun kernel() for corrected transitions")
        t, subs = (p._vt_sc, p._subs_sc) if sc else (p.amplitudes, p._subs)
        if t is None or len(t) != len(subs):
            raise ValueError('complete PT2 amplitudes are required')
    n, nc, a = first.mo_coeff.shape[1], first.mc.ncore, first.mc.ncas
    dims = dict(c=nc, a=a, v=n-nc-a)
    nd = max(p.ci.size for p in pts)
    words = 32*n*n + 8*max(sum(k*k for k in p.ci.shape) for p in pts)
    words += 8*nd*a*a
    if order != 'reference':
        # Raw tensors for two states, ordered half strings, active products
        # and scratch for the current contraction. No external determinants.
        raw = sum(prod(C._shape(p, dims)) for p in M.PATTERNS)
        rank = 3 if order == 'first' else 4
        words += (len(pts)+6)*raw + 20*nd*a**4 + 8*a**(2*rank)
    if interaction:
        from electrolites._mrpt2_interaction import _extra
        words += _extra(pts, dims)
    if 8.e-6*words >= max_memory:
        raise MemoryError('contracted spin tensor workspace exceeds max_memory')
    return dims


def _column(first, p, s, order, kind):
    ci, axes = _frame(first, p, s)
    raw, norm = {}, 0.
    if order != 'reference':
        raw, norm = _primal(p) if p.coupled else N._raw_amplitudes(p, kind)
        if not np.isfinite(norm) or norm < 0.:
            raise ValueError('expected a finite first-order norm')
        raw, norm = _rotate_amplitudes(p, axes, raw, norm)
    return _Column(ci, tuple(p.nelecas), raw, norm)


def _checked_pair(dims, xp, left, right, order):
    ov, blocks = _pair(dims, xp, left, right, order)
    if not np.isfinite(blocks).all() or not np.isfinite(ov):
        raise ArithmeticError('nonfinite contracted transition')
    for i, n in enumerate(left.ne):
        if not np.isclose(blocks[i, i].trace(), (dims['c']+n)*ov, atol=1.e-8, rtol=0.):
            raise ArithmeticError('contracted transition fails spin trace')
    return ov, blocks


def transition(bra, ket, *, kind='fic', order='full', max_memory=2000.):
    """Spin blocks of two single-state PT2 results without a full MO CI expansion.

    Choose CASPT2, CASPT2-K or FICNEVPT2 on both sides. For the last
    use kind='sc' to select the strongly contracted amplitudes. The
    inactive, active and virtual spaces must match separately. For
    'full' each reference plus first-order vector is normalized separately.
    'reference', 'first' and 'expanded' keep respectively terms of degree
    zero, through one and through two in the first-order vectors.
    """
    dims = _check((bra, ket), order, kind, max_memory)
    s = bra.mol.intor_symmetric('int1e_ovlp')
    left = _column(bra, bra, s, order, kind)
    right = left if ket is bra else _column(bra, ket, s, order, kind)
    ov, blocks = _checked_pair(dims, bra.xp, left, right, order)
    return Transition(ov, .5*(left.ne[0]-left.ne[1]), .5*(right.ne[0]-right.ne[1]),
                      blocks, bra.mo_coeff.copy(), bra.mol)


def _somf(g, a, b, z):
    """All M components from the highest-weight blocks."""
    if a == b and a > 0.:
        xyz = np.einsum('kpq,pq->k', z, g[0, 0]-g[1, 1])/(2*a)
        return 1j*np.einsum('k,kij->ij', xyz, _spin(a))
    if a == b+1.:
        return _cross_spin(b, np.einsum('kpq,pq->k', z, g[0, 1]))
    if b == a+1.:
        return _cross_spin(a, np.einsum('kpq,pq->k', z, g[1, 0].T)).conj().T
    return np.zeros((int(2*a+1), int(2*b+1)), complex)


def _highest(p):
    return _highest_vector(p.ci, p.mc.ncas, p.nelecas)


def _highest_vector(v, n, ne):
    s = .5*(ne[0]-ne[1])
    ss = fci.spin_op.contract_ss(np.ascontiguousarray(v), n, ne)
    if s < 0. or np.linalg.norm(ss-s*(s+1)*v) > 1.e-7:
        raise ValueError('SOMF requires pure highest-weight roots')
    return s


def somf_block(bra, ket, somf_ao, *, kind='fic', order='full', max_memory=2000.):
    """Raw spin-orbit block in hartree for pure M=S roots, M descending.

    Pass three real antisymmetric AO matrices including the Breit-Pauli
    prefactor. No orthogonalization or energy mixing is performed.
    """
    tr = transition(bra, ket, kind=kind, order=order, max_memory=max_memory)
    _highest(bra)
    _highest(ket)
    z = host(somf_ao)
    n = bra.mol.nao
    if (z.shape != (3, n, n) or z.dtype.kind not in 'iuf' or not np.isfinite(z).all()
            or np.max(abs(z+z.swapaxes(1, 2))) > 1.e-10):
        raise ValueError('expected three finite real antisymmetric AO matrices')
    return _somf(tr.spin_blocks(True), tr.bra_ms, tr.ket_ms, .5*(z-z.swapaxes(1, 2)))


def state_interaction(results, somf_ao, *, kind='fic', order='full', shifts=None,
                      max_memory=2000.):
    """SOC, one-body moments and static fields with contracted PT2 spin tensors.

    Supply orthogonal pure M=S roots from the same PT2 model, frozen
    subspace and Hamiltonian. The density order selects the transition
    operators. The corresponding PT2 energy diagonals are kept at all
    orders. Optional shifts are additive energies in hartree. Two-body
    spin-spin coupling is unavailable. See docs/M5_MRPT2_SPIN_INTERACTION.md.
    """
    from electrolites._mrpt2_interaction import assemble
    return assemble(tuple(results), somf_ao, kind, order, shifts, max_memory)
