"""Unrelaxed spin-traced densities for spin-adapted DMRG-NEVPT2.

The same first-order amplitudes enter the SC and FIC energy and property
calculations. Reduce both excitation strings with a one-electron operator
between them before contracting with the ordered active densities.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

from electrolites import caspt2_gpu as C
from electrolites import mrpt2_sym as M
from electrolites import nevpt2_density as N
from electrolites._population import host
from electrolites.dmrg_nevpt2 import DMRGNEVPT2, DMRGQDNEVPT2
from electrolites.fic_mrci import _density_terms

__all__ = ['Density', 'density', 'StateDensities', 'state_densities']


@dataclass
class Density(N._Observables):
    """Spin-summed one-body density in the solver MO basis. norm = <1|1>."""
    mol: object
    mo_coeff: np.ndarray
    dm1: np.ndarray
    norm: float
    e_tot: float

    @property
    def dm1_ao(self):
        return self.mo_coeff @ self.dm1 @ self.mo_coeff.T


def _numerator(data, left, right, *, linear=False):
    """<bra(0)+bra(1)|E_pq|ket(0)+ket(1)> for the correlated orbitals."""
    xp = data.xp
    n = sum(data.dims.values())
    out = xp.zeros((n, n))
    b = {'0': None, **{p: a for p, a in left.items() if a.size}}
    k = {'0': None, **{p: a for p, a in right.items() if a.size}}
    for s, t in product('cav', repeat=2):
        ns, nt = data.dims[s], data.dims[t]
        if not ns or not nt:
            continue
        block = xp.zeros((ns, nt))
        axes = [('x', s), ('y', t)]
        for p, q in product(b, k):
            if linear and p != '0' and q != '0':
                continue
            terms = _density_terms(p, q, s, t)
            if not terms:
                continue
            args = []
            if p != '0':
                args.append((C._free(p, 'b'), b[p]))
            if q != '0':
                args.append((C._free(q, 'k'), k[q]))
            M.contract_terms(terms, axes, data, args, block)
        i, j = data.off[s], data.off[t]
        out[i:i+ns, j:j+nt] = block
    return host(out)


def _data(pt, ket, full):
    """An independent view, with the correct phase for a transition."""
    ci = pt.ci
    if ket is ci:
        strings = dict(pt._data.strings)
        if full:
            fourth = pt._rdm4
            if fourth is None:
                fourth = pt.mc.fcisolver._rdms(ci, ci, ci.norb, ci.nelec, 4, False)[3]
            strings[('E',)*4] = pt.xp.asarray(fourth)
    elif full:
        d1, *high = pt.mc.fcisolver._rdms(ci, ket, ci.norb, ci.nelec, 4, False)
        strings = {('E',)*i: pt.xp.asarray(a)
                   for i, a in enumerate([d1.T, *high], start=1)}
        strings[()] = 0.  # distinct, orthonormal roots of one batch
    else:
        strings = pt.transition_strings(ket)
    return pt._data.transition(strings)


def _check(pt, kind, order, normalization):
    if not isinstance(pt, DMRGNEVPT2):
        raise TypeError('a DMRGNEVPT2 calculation is required')
    if kind not in ('fic', 'sc'):
        raise ValueError("kind must be 'fic' or 'sc'")
    if order not in ('full', 'first'):
        raise ValueError("order must be 'full' or 'first'")
    if normalization not in ('exact', 'expanded'):
        raise ValueError("normalization must be 'exact' or 'expanded'")
    if pt.e_corr is None:
        pt.kernel()
    if not pt.converged:
        raise ValueError('a converged NEVPT2 solution is required')
    if pt.xp is not pt._data.xp:
        raise ValueError('backend changed after the energy calculation')


def density(pt, kind='fic', order='full', normalization='exact'):
    """Return the unrelaxed one-body expectation of |0> + |1>.

    kind selects FIC or SC. The full density uses exact normalization or
    its second-order expansion. order='first' omits terms quadratic in
    |1>. Only stored class H amplitudes are supported. The optional
    block2 solver provides all ordered strings in the original active
    basis. The result is spin summed.
    """
    _check(pt, kind, order, normalization)
    raw, norm = N._raw_amplitudes(pt, kind)
    full = order == 'full'
    data = _data(pt, pt.ci, full)
    d = _numerator(data, raw, raw, linear=not full)
    if full:
        if normalization == 'exact':
            d /= 1. + norm
        else:
            d -= norm * _numerator(data, {}, {})
    n = pt.mo_coeff.shape[1]
    nf = pt.nfrozen
    dm = np.zeros((n, n))
    dm[range(nf), range(nf)] = 2.
    dm[nf:, nf:] = .5 * (d + d.T)
    if (not np.isfinite(dm).all() or abs(dm.trace()-pt.mol.nelectron) > 1.e-7
            or np.max(abs(d-d.T)) > 1.e-7):
        raise ArithmeticError('unrelaxed density fails trace or symmetry checks')
    energy = pt.e_tot if kind == 'fic' else pt.e_tot_sc
    return Density(pt.mol, pt.mo_coeff.copy(), dm, norm, energy)


@dataclass
class StateDensities:
    """Spin-traced state and transition matrices after Van Vleck mixing.

    dm1[i,j,p,q] = <i|E_qp|j> in the first root's canonical orbital frame.
    gram is the first-order overlap <1_I|1_J> before mixing. It is None
    at reference order. Dipoles include the nuclear contribution.
    """
    mol: object
    mo_coeff: np.ndarray
    e_tot: np.ndarray
    dm1: np.ndarray
    gram: np.ndarray | None
    order: str

    @property
    def dm1_ao(self):
        c = self.mo_coeff
        return c @ self.dm1 @ c.T

    def natural_orbitals(self, state):
        """Descending occupations and corresponding AO coefficient columns."""
        if (not isinstance(state, (int, np.integer)) or isinstance(state, bool)
                or not 0 <= state < len(self.e_tot)):
            raise ValueError('invalid state index')
        occ, c = np.linalg.eigh(self.dm1[state, state])
        return occ[::-1], self.mo_coeff @ c[:, ::-1]

    def dipole(self, origin=(0., 0., 0.)):
        """All real dipole matrix elements in e bohr, shape (m, m, 3)."""
        origin = np.asarray(origin)
        if origin.shape != (3,) or origin.dtype.kind not in 'iuf' or not np.isfinite(origin).all():
            raise ValueError('origin must contain three finite real coordinates')
        with self.mol.with_common_origin(origin):
            r = self.mol.intor_symmetric('int1e_r')
        nuclear = self.mol.atom_charges() @ (self.mol.atom_coords() - origin)
        return (np.eye(len(self.e_tot))[:, :, None] * nuclear
                - np.einsum('xpq,ijqp->ijx', r, self.dm1_ao))


def _common_amplitudes(first, pt, kind, s):
    """Express each external index in a single orthonormal orbital frame."""
    amp, norm = N._raw_amplitudes(pt, kind)
    if first is pt:
        return amp, norm
    data, xp = pt._data, pt.xp
    trans = {}
    for a in 'cv':
        start = pt.nfrozen + data.off[a]
        sl = slice(start, start + data.dims[a])
        c, d = first.mo_coeff[:, sl], pt.mo_coeff[:, sl]
        u = c.T @ s @ d
        if not np.allclose(c @ u, d, atol=1.e-8, rtol=1.e-8):
            raise ValueError('external orbital spaces disagree')
        trans[a] = xp.asarray(u)
    for p, a in amp.items():
        if not a.size:
            continue
        for i, (_, space) in enumerate(C._free(p, '')):
            if space != 'a':
                a = xp.moveaxis(xp.tensordot(trans[space], a, axes=(1, i)), 0, i)
        amp[p] = a
    return amp, norm


def _overlap(data, left, right):
    """Overlap of two first-order functions via the active metric."""
    out = data.xp.zeros(())
    for p, a in left.items():
        for q, b in right.items():
            if not a.size or not b.size:
                continue
            terms = C._overlap_terms(p, q)
            if terms:
                M.contract_terms(terms, [], data, [(C._free(p, 'b'), a),
                                                   (C._free(q, 'k'), b)], out)
    return float(out)


def _rotate(d, u):
    return np.einsum('ik,ijpq,jl->klpq', u, d, u, optimize=True)


def state_densities(qd, order='reference'):
    """Spin-summed QD-NEVPT2 state and transition one-particle densities.

    'reference' uses the revised CAS vectors. 'first' adds the terms
    linear in the first-order functions. 'full' symmetrically orthogonalizes
    the complete set of corrected vectors |0>+|1> before applying qd.si.
    'expanded' retains the terms of that expression through second order.
    The last three conventions need stored ijab amplitudes.
    """
    if not isinstance(qd, DMRGQDNEVPT2):
        raise TypeError('a DMRGQDNEVPT2 calculation is required')
    if order not in ('reference', 'first', 'full', 'expanded'):
        raise ValueError('invalid density order')
    if not qd.converged:
        raise ValueError('solve QD-NEVPT2 first')
    pts = qd.pts
    first, m = pts[0], len(pts)
    nf, c = first.nfrozen, first.mo_coeff
    n = c.shape[1]
    data = first._data
    nc, na = data.dims['c'], data.dims['a']
    act = slice(nc, nc + na)
    shape = (m, m, n-nf, n-nf)
    zero = np.zeros(shape)
    full = order in ('full', 'expanded')
    gram, amps, norms = None, [], []
    if order != 'reference':
        s = first.mol.intor_symmetric('int1e_ovlp')
        gram = np.zeros((m, m))
        for p in pts:
            _check(p, qd.contraction, order if not full else 'full', 'exact')
            a, norm = _common_amplitudes(first, p, qd.contraction, s)
            amps.append(a)
            norms.append(norm)
    d = np.zeros(shape)
    for i, pt in enumerate(pts):
        for j in range(i, m):
            ket = pts[j].ci
            if pt.ci._batch is not ket._batch or (i != j and pt.ci.root == ket.root):
                raise ValueError('expected distinct roots of one DMRG solve')
            if i == j:
                zero[i, i, range(nc), range(nc)] = 2.
            d1 = pt.mc.fcisolver._rdms(pt.ci, ket, na, pt.ci.nelec, 1, True)[0]
            zero[i, j, act, act] = d1.T
            zero[j, i] = zero[i, j].T
            if order == 'reference':
                continue
            pair = _data(pt, ket, full)
            gram[i, j] = gram[j, i] = _overlap(pair, amps[i], amps[j])
            if i == j and not np.isclose(gram[i, i], norms[i], atol=2.e-9, rtol=1.e-7):
                raise ArithmeticError('first-order norm disagrees with the metric')
            d[i, j] = _numerator(pair, amps[i], amps[j], linear=not full)
            d[j, i] = d[i, j].T
            del pair
    if order == 'reference':
        d = zero
    elif order == 'expanded':
        corr = np.einsum('ik,kjpq->ijpq', gram, zero)
        d -= .5*(corr + corr.transpose(1, 0, 3, 2))
    elif order == 'full':
        w, v = np.linalg.eigh(gram)
        if w.min() < -1.e-9:
            raise ArithmeticError('first-order Gram matrix is indefinite')
        d = _rotate(d, (v / np.sqrt(1. + w)) @ v.T)
    dm = np.zeros((m, m, n, n))
    dm[:, :, nf:, nf:] = _rotate(d, qd.si).swapaxes(-1, -2)
    for j in range(m):
        dm[j, j, range(nf), range(nf)] = 2.
    if (not np.isfinite(dm).all()
            or np.max(abs(dm.trace(axis1=2, axis2=3)-np.eye(m)*qd.mol.nelectron)) > 1.e-7
            or np.max(abs(dm-dm.transpose(1, 0, 3, 2))) > 1.e-7):
        raise ArithmeticError('mixed density fails trace or adjoint checks')
    return StateDensities(first.mol, c.copy(), qd.e_tot.copy(), dm, gram, order)
