"""One-body spin operators in the common XMS-CASPT2 MS-MR space."""

from copy import copy
from itertools import product
from math import prod

import numpy as np

from electrolites import _msmr_density as union
from electrolites import caspt2_gpu as C
from electrolites import mrpt2_spin as spin
from electrolites import mrpt2_sym as M
from electrolites import multistate_pt2_spin as multi
from electrolites._mrpt2_density import _frame, _rotate_amplitudes
from electrolites._mrpt2_interaction import _common, _extra, _Table, _table
from electrolites.mrpt2_multistate import MSCASPT2
from electrolites.nonorthogonal import _same_basis


class _Pairs:
    """Active strings with separate left and right source axes."""

    def __init__(self, dims, xp, bra, ket):
        self.dims = dict(dims, s=len(bra), r=len(ket))
        self.xp = xp
        self.off = dict(c=0, a=dims['c'], v=dims['c']+dims['a'])
        self.bra, self.ket = bra, ket
        self.strings = {}

    def string(self, kinds):
        if kinds not in self.strings:
            m, k, n = (self.dims[t] for t in 'sra')
            z = self.xp.empty((m, k)+(n,)*(2*len(kinds)))
            for i, j in product(range(m), range(k)):
                pair = spin._TensorData(self.dims, np, self.bra[i], self.ket[j])
                z[i, j] = self.xp.asarray(pair.string(kinds))
            self.strings[kinds] = z
        return self.strings[kinds]


def _tensor(dims, xp, bra, ket, left, right, linear):
    """Traceless or spin-flip tensor between two target manifolds."""
    data = _Pairs(dims, xp, bra, ket)
    tensor, _ = union._contract(data, left, other=right, operator=spin._terms,
                                linear=linear)
    if bra[0].ne != ket[0].ne:
        tensor *= (-1)**dims['c']
    return tensor


def _model(p):
    return p.coupled, p.shift, p.imag_shift, p.canonical_active, p._lindep()


def _inputs(solvers, order, max_memory):
    if any(not isinstance(ms, MSCASPT2) or not ms.msmr for ms in solvers):
        raise ValueError('use a common MS-MR model across spin sectors')
    if not all(ms.converged for ms in solvers):
        raise ValueError('solve and converge MS-MR first')
    pts = [union._check(ms, order, max_memory) for ms in solvers]
    first = pts[0]
    n, c, a = first.mo_coeff.shape[1], first.mc.ncore, first.mc.ncas
    dims = dict(c=c, a=a, v=n-c-a)
    for p in pts:
        if p.xp is not first.xp or _model(p) != _model(first):
            raise ValueError('use a common MS-MR model and backend across spin sectors')
        if (not _same_basis(first.mol, p.mol) or p.mo_coeff.shape != first.mo_coeff.shape
                or (p.mc.ncore, p.mc.ncas) != (c, a)
                or 2*c+sum(p.nelecas) != first.mol.nelectron):
            raise ValueError('the geometry, AO basis, electron count and orbital spaces must match')
    m = sum(p._nstates for p in pts)
    pairs = sum(p._nstates**2 for p in pts)
    nd = max(p.ci.size for p in pts)
    words = _extra(pts, dims)+32*m*m*n*n+8*m*nd+8*nd*a*a
    if order != 'reference':
        rank = 3 if order == 'first' else 4
        raw = sum(prod(C._shape(k, dims)) for k in M.PATTERNS)
        words += 5*pairs*raw+20*nd*a**4+(8*pairs+4)*a**(2*rank)
    if 8.e-6*words >= max_memory:
        raise MemoryError('joint spin tensor workspace exceeds max_memory')
    return pts, dims


def _columns(pts, dims, solvers, s, order):
    """Align every reference and both amplitude axes in the first MO frame."""
    reps, sectors, amplitudes, labels, seen = [], [], [], [], set()
    for p, ms in zip(pts, solvers, strict=True):
        cols = []
        view = copy(p)
        for i, ci in enumerate(p.ci_ms):
            view.ci = ci
            total_spin = spin._highest(view)
            if i == 0:
                if total_spin in seen:
                    raise ValueError('provide one MS-MR calculation per spin')
                seen.add(total_spin)
            v, axes = _frame(pts[0], view, s)
            cols.append(spin._Column(v, tuple(p.nelecas), {}, 0.))
            labels.append((total_spin, i))
        flat = np.array([col.ci.ravel() for col in cols])
        if not np.allclose(flat @ flat.T, np.eye(len(cols)), atol=1.e-9, rtol=0.):
            raise ValueError('expected orthonormal MS-MR reference vectors')
        # The joint object has no state-specific e_ref. The first rotated
        # reference diagonal is the raw effective matrix minus its correction.
        view.ci = p.ci_ms[0]
        view.e_ref = ms.heff_raw[0, 0]-p.b[0, 0]
        reps.append(view)
        sectors.append(cols)
        if order != 'reference':
            raw, _ = _rotate_amplitudes(p, axes, union._raw(p), None, leading=2)
            amplitudes.append(raw)
    _common(reps, [cols[0] for cols in sectors], dims, s)
    return sectors, amplitudes, labels


def _moments(pts, dims, sectors, amps, s, order):
    """Unmixed numerators in the first frame, restoring occupied frozen pairs."""
    n = sum(dims.values())
    m = sum(map(len, sectors))
    table = _Table(np.eye(m), np.zeros((m, m, 2, 2, n, n)))
    linear = order == 'first'
    slices = []
    start = 0
    for i, (p, cols) in enumerate(zip(pts, sectors, strict=True)):
        sl = slice(start, start+len(cols))
        start = sl.stop
        slices.append(sl)
        _, scalar, gram = union._moments(p, order)
        if not linear:
            table.overlaps[sl, sl] += gram
        u = pts[0].mo_coeff.T @ s @ p.mo_coeff
        f = p.nfrozen
        scalar = u[:, f:] @ scalar @ u[:, f:].T
        scalar += 2*table.overlaps[sl, sl, None, None]*(u[:, :f] @ u[:, :f].T)
        for j, other in enumerate(sectors[:i+1]):
            delta = cols[0].ne[0]-other[0].ne[0]
            if abs(delta) > 1 or (not delta and cols[0].ne[0] == cols[0].ne[1]):
                # The rank-one spin tensor between pure singlets is zero.
                if not delta:
                    for k in (0, 1):
                        table.blocks[sl, sl, k, k] = .5*scalar
                continue
            t = _tensor(dims, p.xp, cols, other, amps[i], amps[j], linear)
            if delta:
                a, b = (0, 1) if delta > 0 else (1, 0)
                table.blocks[sl, slices[j], a, b] = t
                table.blocks[slices[j], sl, b, a] = t.transpose(1, 0, 3, 2)
            else:
                table.blocks[sl, sl, 0, 0] = .5*(scalar+t)
                table.blocks[sl, sl, 1, 1] = .5*(scalar-t)
    return table


def assemble(solvers, order, max_memory):
    pts, dims = _inputs(solvers, order, max_memory)
    first = pts[0]
    s = first.mol.intor_symmetric('int1e_ovlp')
    sectors, amps, labels = _columns(pts, dims, solvers, s, order)
    cols = sum(sectors, [])
    zero = None
    if order in ('reference', 'expanded'):
        zero = _table(cols, dims, first.xp, 'reference')
    raw = zero if order == 'reference' else _moments(pts, dims, sectors, amps, s, order)
    norms = np.concatenate([p.norm_ms for p in pts])
    out, gram = multi._mixed(raw, zero, order, solvers, norms)
    numbers = tuple(tuple(k+dims['c'] for k in col.ne) for col in cols)
    return multi._result(first, solvers, labels, order, 'xms-caspt2-msmr', gram,
                         numbers, out)
