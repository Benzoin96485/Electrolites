"""State interaction in the common PT2 frame from one-body spin tensors."""

from dataclasses import dataclass, field

import numpy as np
from pyscf import fci

from electrolites import caspt2_gpu as C
from electrolites import mrpt2_spin as spin
from electrolites._population import host
from electrolites.caspt2k import CASPT2K
from electrolites.fic_mrci_transitions import _interaction

_TILE = 128
_TOL = 1.e-8


def _extra(pts, dims):
    """Extra floating-point words for integral checks and interaction data."""
    n, m = sum(dims.values()), len(pts)
    size = sum(1+abs(p.nelecas[0]-p.nelecas[1]) for p in pts)
    words = 12*m*m*n*n + 32*size*size + m*max(p.ci.size for p in pts)
    if m == 1:
        return words
    f = pts[0].nfrozen
    if any(p.nfrozen != f for p in pts):
        raise ValueError('state interaction requires a common frozen subspace')
    rank = 0
    for p in pts:
        if p._data.L is not None:
            df = p._data.L.gdf
            rank = max(rank, (df.df if p.xp is np else df).get_naoaux())
    if any(p._data.L is None for p in pts):
        words += 5*(n-f)**4
    if rank:
        words += 6*pts[0].mol.nao**2*rank
    words += 6*min(_TILE, (n-f)**2)*(n-f)**2
    return words + 4*(dims['c']-f+dims['a'])**4


@dataclass
class _Hamiltonian:
    h: np.ndarray
    pairs: np.ndarray
    fitted: bool

    def rows(self, sl):
        x = self.pairs[sl]
        return x @ self.pairs.T if self.fitted else x

    def projected(self, nc, na):
        """CAS electronic Hamiltonian after closing the correlated core."""
        o = nc+na
        if self.fitted:
            l = self.pairs.reshape(len(self.h), len(self.h), -1)[:o, :o]
            g = np.einsum('ijP,klP->ijkl', l, l, optimize=True)
        else:
            g = self.pairs.reshape((len(self.h),)*4)[:o, :o, :o, :o]
        c, a = slice(None, nc), slice(nc, o)
        h = self.h[a, a]+2*np.einsum('pqii->pq', g[a, a, c, c])
        h -= np.einsum('piiq->pq', g[a, c, c, a])
        cc = g[c, c, c, c]
        e = 2*np.trace(self.h[c, c])+2*np.einsum('iijj', cc)-np.einsum('ijji', cc)
        return h, g[a, a, a, a], e

    def check(self, other):
        if not np.allclose(self.h, other.h, atol=_TOL, rtol=0.):
            raise ValueError('state interaction requires a common spin-free Hamiltonian')
        if self.fitted and other.fitted and np.array_equal(self.pairs, other.pairs):
            return
        for i in range(0, len(self.pairs), _TILE):
            sl = slice(i, i+_TILE)
            if not np.allclose(self.rows(sl), other.rows(sl), atol=_TOL, rtol=0.):
                raise ValueError('state interaction requires common repulsion integrals')


def _integrals(first, p, s):
    """Rotate into the first MO frame, with no fourth-power RI expansion."""
    f = first.nfrozen
    common = first.mo_coeff[:, f:]
    n = common.shape[1]
    u = common.T @ s @ p.mo_coeff
    if f != p.nfrozen or np.max(abs(u[:, :f]), initial=0.) > 1.e-9:
        raise ValueError('state interaction requires a common frozen subspace')
    v = u[:, f:]
    data = p._data
    h = host(data.tensors['h1'])
    if first is not p:
        h = v @ h @ v.T
    if data.L is not None:
        pairs = host(data.L.gdf.lmo(common, common))
    else:
        pairs = host(data.eri)
        if first is not p:
            pairs = np.einsum('ip,jq,kr,ls,pqrs->ijkl', v, v, v, v, pairs, optimize=True)
    return _Hamiltonian(h, pairs.reshape(n*n, -1), data.L is not None)


def _common(pts, columns, dims, s):
    """Compare h, ERIs and the frozen-pair plus nuclear energy constant."""
    if len(pts) == 1:
        return
    first = pts[0]
    common = _integrals(first, first, s)
    na = dims['a']
    h, g, e = common.projected(dims['c']-first.nfrozen, na)
    constant = None
    for p, col in zip(pts, columns, strict=True):
        if p is not first:
            common.check(_integrals(first, p, s))
        offset = p.e_ref-e-fci.direct_spin1.energy(h, g, col.ci, na, col.ne)
        if not np.isfinite(offset) or constant is not None and abs(offset-constant) > _TOL:
            raise ValueError('state interaction requires a common Hamiltonian constant')
        if constant is None:
            constant = offset


@dataclass
class _Table:
    overlaps: np.ndarray
    blocks: np.ndarray


@dataclass
class _State:
    """Highest-weight one-body data consumed by qdpt.state_interaction."""
    s: float
    nelec: tuple
    norb: int
    energy: float
    label: str
    index: int
    table: _Table = field(repr=False)

    def _indices(self, other):
        if getattr(other, 'table', None) is not self.table:
            raise ValueError('roots must share a transition table')
        return self.index, other.index

    def overlap(self, other):
        return self.table.overlaps[self._indices(other)]

    def spin_blocks(self, other):
        g = self.table.blocks[self._indices(other)]
        return {(s, t): g[s, t] for s in (0, 1) for t in (0, 1)}


def _states(energies, spins, label, table):
    """Keep the compact one-body data independent of the submitted solvers."""
    states = []
    n = table.blocks.shape[-1]
    for i, (energy, (na, nb)) in enumerate(zip(energies, spins, strict=True)):
        states.append(_State(.5*(na-nb), (na, nb), n, float(energy), f'{label} {i}', i, table))
    return states


def _table(cols, dims, xp, order, *, raw=False):
    n, m = sum(dims.values()), len(cols)
    out = _Table(np.empty((m, m)), np.zeros((m, m, 2, 2, n, n)))
    # Multistate mixing needs the full unnormalized numerator and metric.
    if raw:
        order = 'raw'
    for i, a in enumerate(cols):
        for j in range(i+1):
            ov, g = spin._checked_pair(dims, xp, a, cols[j], order)
            if not raw and abs(ov-float(i == j)) > _TOL:
                raise ValueError('state interaction requires orthogonal normalized contracted states')
            out.overlaps[i, j] = out.overlaps[j, i] = ov
            out.blocks[i, j] = g
            out.blocks[j, i] = g.transpose(1, 0, 3, 2)
    return out


def assemble(pts, somf_ao, kind, order, shifts, max_memory):
    dims = spin._check(pts, order, kind, max_memory, interaction=True)
    first = pts[0]
    sc = kind == 'sc'
    energies = [p.e_tot_sc if sc else p.e_tot for p in pts]
    for p in pts:
        spin._highest(p)
    s = first.mol.intor_symmetric('int1e_ovlp')
    cols = [spin._column(first, p, s, order, kind) for p in pts]
    _common(pts, cols, dims, s)
    table = _table(cols, dims, first.xp, order)
    model = 'sc-nevpt2' if sc else 'fic-nevpt2'
    options = {}
    if type(first) in (C.CASPT2, CASPT2K):
        options.update(coupled=first.coupled, shift=first.shift, imag_shift=first.imag_shift)
        if type(first) is CASPT2K:
            model = 'caspt2k'
            options.update(active_basis=first.active_basis, treg=first.treg)
        else:
            model = 'caspt2'
            options.update(ipea=first.ipea, ipea_basis=first.ipea_basis)
    numbers = [tuple(k+dims['c'] for k in col.ne) for col in cols]
    states = _states(energies, numbers, model, table)
    out = _interaction(states, first.mo_coeff, first.mol, model, somf_ao, shifts)
    out.metadata.update(all_electron_vectors=False, contracted_spin_tensors=True,
                        diagonal=model, kind=kind, density_order=order, **options)
    return out
