"""Dyall second-order perturbation theory for a single spin-coupled CSF.

The active electrons are the singly occupied orbitals of a CSF-ROHF. We
diagonalize each class in its actual span, using the full active Hamiltonian
even when the CSF is far from a CAS eigenstate. See docs/M5_CSF_ROPT2.md.
"""
from functools import lru_cache
from itertools import chain, product
from math import comb
from numbers import Integral
import warnings

import numpy as np
from scipy import sparse
from pyscf import ao2mo, df
from pyscf.fci import cistring, direct_spin1

from . import _csf_projection, csf_rohf
from ._csf_gradient import gradient
from ._csf_numgrad import numerical_gradient
from ._population import array_module, host, real_array
from .mrpt2_ref import FullSpace, embed_ci

__all__ = ['kernel', 'gradient', 'numerical_gradient']


def _span(columns, thresh):
    """Orthogonal basis after removing null directions of the Gram matrix."""
    q, s, _ = np.linalg.svd(columns, full_matrices=False)
    return q[:, s*s > thresh]


class _Active:
    """Active FCI Hamiltonian blocks for different numbers of alpha and beta electrons."""

    def __init__(self, h, g, csf, projector='dense'):
        self.projector = projector
        self.h, self.g = h, g
        self.n = len(csf)
        self.nelec = (csf.count('+'), csf.count('-'))
        self.ci = csf_rohf.ci_vector(csf)
        self.blocks = {}

    def matrix(self, na, nb):
        k = (na, nb)
        if k not in self.blocks:
            size = comb(self.n, na)*comb(self.n, nb)
            self.blocks[k] = direct_spin1.pspace(self.h, self.g, self.n, k, np=size)[1]
        return self.blocks[k]

    def _basis(self, thresh, *, complement=False):
        """Spin-adapted internal singles and doubles, optionally orthogonal to the CSF."""
        ref = self.ci.ravel()
        if ref.size == 1:
            q = np.ones((1, 0 if complement else 1))
            return sparse.csc_matrix(q) if self.projector == 'sparse' else q
        if self.projector == 'sparse':
            orbitals = range(self.n)
            terms = chain([()], product(orbitals, repeat=2), product(orbitals, repeat=4))
            return _csf_projection.basis(self.ci, self.n, self.nelec, 0, 0, terms, thresh,
                                         complement=complement)[0]
        space = FullSpace(self.n, self.nelec)

        def excitations(v):
            return np.array([space.apply(p, q, v) for p in range(self.n) for q in range(self.n)])

        singles = excitations(self.ci)
        cols = np.vstack([ref, singles.reshape(-1, ref.size),
                          excitations(singles).reshape(-1, ref.size)])
        if complement:
            cols -= (cols @ ref)[:, None]*ref
        return _span(cols.T, thresh)

    def _problem(self, thresh, *, complement=False):
        """Reference energy, H coupling and projected internal Hamiltonian."""
        ref = self.ci.ravel()
        q = self._basis(thresh, complement=complement)
        if self.projector == 'sparse':
            z = sparse.hstack((sparse.csc_matrix(ref[:, None]), q), format='csc')
            projected = self.project(z, 0, 0)
            self.e0 = float(projected[0, 0])
            return q, projected[1:, 0], projected[1:, 1:]
        h = self.matrix(*self.nelec)
        self.e0 = float(ref @ h @ ref)
        return q, q.T @ (h @ ref), q.T @ h @ q

    def cepa0(self, thresh, gap_tol, reference=None):
        """Linearized CI in the reference-orthogonal singles and doubles space.

        For the RI transform, reference is the original SCF energy minus
        the unchanged closed-shell and nuclear energy.
        """
        q, v, a = self._problem(thresh, complement=True)
        shift = self.e0 if reference is None else reference
        a = .5*(a+a.T)-shift*np.eye(len(v))
        d, u = np.linalg.eigh(a)
        if np.any(abs(d) <= gap_tol):
            raise ValueError('singular internal CEPA(0) denominator')
        t = -u @ ((u.T @ v)/d)
        residual = float(np.linalg.norm(a @ t+v))
        if not np.isfinite(residual) or residual > 1e-9*(1+np.linalg.norm(v)):
            raise RuntimeError('inaccurate internal CEPA(0) amplitude solve')
        return dict(e_cepa0=float(v @ t), cepa0_dimension=len(v),
                    cepa0_denominators=d, cepa0_min_abs_gap=float(abs(d).min(initial=np.inf)),
                    cepa0_residual=residual,
                    cepa0_norm2=float(t @ t), cepa0_first_order=(q @ t).reshape(self.ci.shape))

    def internal(self, thresh, cisd_thresh, fallback, root=None):
        """Reference and active single and double excitations at fixed total spin."""
        q, _, h = self._problem(thresh)
        e, u = np.linalg.eigh(h)
        # At a degeneracy the reference weight belongs to the entire
        # eigenspace. Select the normalized projection onto that space.
        amp = (q.T @ self.ci.ravel()) @ u
        idx = np.r_[0, np.flatnonzero(np.diff(e) > 1.e-11)+1]
        weights = np.zeros_like(e)
        weights[idx] = np.add.reduceat(amp**2, idx)
        if root is None:
            root = int(np.argmax(weights))
        elif root >= len(e):
            raise ValueError(f'cisd_root {root} outside CISD dimension {len(e)}')
        elif np.min(abs(np.delete(e, root)-e[root]), initial=np.inf) <= 1.e-11:
            raise ValueError('cisd_root belongs to a degenerate CISD eigenspace')
        failed = weights[root]+1.e-12 < cisd_thresh
        if failed:
            reason = f'CISD reference weight {weights[root]:.8f} below cisd_thresh {cisd_thresh}'
            if fallback == 'error':
                raise ValueError(reason)
            warnings.warn(f'{reason}, using the lowest root by request', RuntimeWarning,
                          stacklevel=3)
            root = 0
        end = np.searchsorted(idx, root, side='right')
        group = slice(root, idx[end] if end < len(idx) else len(e))
        vec = u[:, root]
        if weights[root] > 1.e-24:
            vec = u[:, group] @ amp[group]/np.sqrt(weights[root])
        return e-self.e0, weights, root, (q @ vec).reshape(self.ci.shape), failed

    def project(self, q, nc, nv):
        """Q.T H_act Q. H_act conserves every spectator spin occupation.

        Determinants with the same spectators occur in active FCI order in
        each spin string list. Spectator creation signs cancel within a block.
        """
        if self.projector == 'sparse':
            return _csf_projection.project(self.h, self.g, self.n, self.nelec, q, nc, nv)
        n = self.n
        mask = ((1 << n)-1) << nc

        def sectors(ne):
            other = cistring.make_strings(range(nc+n+nv), nc+ne) & ~mask
            for x in np.unique(other):
                yield nc+ne-int(x).bit_count(), np.flatnonzero(other == x)

        s = q.shape[1]
        dim = comb(nc+n+nv, self.nelec[0]+nc)
        z = q.reshape(dim, -1, s)
        result = np.zeros((s, s))
        for na, ia in sectors(self.nelec[0]):
            for nb, ib in sectors(self.nelec[1]):
                b = z[ia[:, None], ib].reshape(-1, s)
                if abs(b).max() > 1.e-14:
                    result += b.T @ self.matrix(na, nb) @ b
        return result


# For fixed external holes i <= j and particles a <= b, H|0> is a
# linear combination of E_pq and E_pq E_rs on the reference. The keys
# below are these strings in application order (rightmost acts first).
# h includes the closed-shell potential. Place E_uv on the *left* of
# E_at in Va to absorb the one-body subtraction in the two-body term.
def _channels(name, same):
    if name == 'Vi':
        return ('ti', 'tiuv')
    if name == 'Va':
        return ('at', 'uvat')
    if name == 'Via':
        return ('ai', 'aitu', 'tiau')
    if name == 'Vij':
        return ('tiui' if same else 'tiuj',)
    if name == 'Vab':
        return ('atau' if same else 'atbu',)
    if name == 'Vija':
        return ('aiti',) if same else ('aitj', 'ajti')
    if name == 'Viab':
        return ('aiat',) if same else ('aibt', 'biat')
    raise KeyError(name)


def _terms(n, channels):
    """Spectator counts and active excitation indices in coupling order."""
    keys = set(''.join(channels))
    nc, nv = len(keys & set('ij')), len(keys & set('ab'))
    ext = dict(i=0, j=1, a=nc+n, b=nc+n+1)
    terms, indices = [], []
    for ops in channels:
        letters = [s for s in ops if s in 'tuv']
        idx = (np.indices((n,)*len(letters)).reshape(len(letters), -1)
               if letters else np.empty((0, 1), int))
        indices.append(dict(zip(letters, idx)))
        for row in idx.T:
            mo = dict(ext, **dict(zip(letters, row + nc)))
            terms.append(tuple(mo[k] for k in ops))
    return nc, nv, terms, indices


def _model(active, ci, channels, thresh):
    """Orthonormal Dyall eigenstates for one representative set of spectators."""
    n = active.n
    nc, nv, terms, indices = _terms(n, channels)
    if active.projector == 'sparse':
        if ci is active.ci:
            q, w = _csf_projection.basis(ci, n, active.nelec, nc, nv, terms, thresh,
                                         coupling=True)
            if q.shape[1] == 0:
                return None
            projected = active.project(q, nc, nv)
        else:
            model = _csf_projection.correlated(active.h, active.g, ci, n, active.nelec,
                                               nc, nv, terms, thresh)
            if model is None:
                return None
            projected, w = model
        e, u = np.linalg.eigh(projected)
        return e, u.T @ w, indices

    ref, nelec = embed_ci(ci, nc, n, active.nelec, nc+n+nv)
    space = FullSpace(nc+n+nv, nelec)

    @lru_cache(maxsize=None)
    def apply(p, q):
        return space.apply(p, q, ref)

    def column(term):
        col = apply(*term[-2:])
        return col if len(term) == 2 else space.apply(*term[:2], col)

    raw = np.stack([column(t).ravel() for t in terms], axis=1)
    q = _span(raw, thresh)
    if q.shape[1] == 0:
        return None
    e, u = np.linalg.eigh(active.project(q, nc, nv))
    return e, (q @ u).T @ raw, indices


def _indices(xp, name, same, nc, nv):
    """Unique external labels for each equality pattern."""
    cols = {}
    for count, first, second in ((nc, 'i', 'j'), (nv, 'a', 'b')):
        if first in name:
            if second in name and not same:
                cols[first], cols[second] = xp.triu_indices(count, 1)
            else:
                cols[first] = xp.arange(count)
                if second in name:
                    cols[second] = cols[first]
    if name in ('Via', 'Vija', 'Viab'):
        ni, na = cols['i'].size, cols['a'].size
        cols = {k: xp.repeat(x, na) if k in 'ij' else xp.tile(x, ni) for k, x in cols.items()}
    return cols


def _external(active, ci, h, g, ec, ev, thresh, gap_tol, batch_size):
    """All external interactions use only (active+virtual, active+closed) pairs."""
    xp = array_module(g)
    n = active.n
    nc, nv = len(ec), len(ev)
    eclass, gaps, dimensions = {}, {}, {}
    absolute, negative = {}, {}
    # Pure external doubles are the ordinary closed-pair MP2 expression.
    energy, gap, closest, count_neg = 0., np.inf, np.inf, 0
    if nv and nc:
        gap = 2*float(ev[0]-ec[-1])
        step = max(1, batch_size//(nv*nc*nc))
        for a in range(0, nv, step):
            d = (ev[a:a+step, None, None, None]+ev[None, None, :, None]
                 -ec[None, :, None, None]-ec[None, None, None, :])
            if gap <= gap_tol:
                closest = min(closest, float(abs(d).min()))
                if closest <= gap_tol:
                    raise ValueError('singular Dyall denominator in Vijab')
                count_neg += int(xp.count_nonzero(d < 0.))
            v = g[n+a:n+a+step, n:, n:, n:]
            energy -= xp.sum(v*(2*v-v.transpose(0, 3, 2, 1))/d)
    eclass['Vijab'], gaps['Vijab'] = float(energy), gap
    dimensions['Vijab'] = nc*nv*(nc*nv+1)//2
    # The ordered MP2 sum visits each off-diagonal pair twice.
    diagonal = int(xp.count_nonzero(ev[:, None] < ec)) if count_neg else 0
    negative['Vijab'] = (count_neg+diagonal)//2
    absolute['Vijab'] = gap if gap > 0. else closest
    if ci is active.ci:
        eh = active.e0
    elif active.projector == 'sparse':
        h2 = direct_spin1.absorb_h1e(active.h, active.g, n, active.nelec, .5)
        eh = float(np.vdot(ci, direct_spin1.contract_2e(h2, ci, n, active.nelec)))
    else:
        eh = float(ci.ravel() @ active.matrix(*active.nelec) @ ci.ravel())
    for name in ('Viab', 'Vab', 'Vija', 'Vij', 'Via', 'Va', 'Vi'):
        energy, gap, dim = 0., np.inf, 0
        closest, count_neg = np.inf, 0
        for same in ((False, True) if 'j' in name or 'b' in name else (False,)):
            cols = _indices(xp, name, same, nc, nv)
            count = len(next(iter(cols.values())))
            if not count:
                continue
            channels = _channels(name, same)
            model = _model(active, ci, channels, thresh)
            if model is None:
                continue
            e, w, slots = model
            e, w = xp.asarray(e-eh), xp.asarray(w)
            if same and name in ('Vij', 'Vab'):
                w *= .5
            dim += len(e)*count
            slots = [{k: xp.asarray(x)[:, None] for k, x in slot.items()} for slot in slots]
            for start in range(0, count, batch_size):
                ext = {k: x[None, start:start+batch_size] for k, x in cols.items()}
                den = e[:, None]+sum(-ec[x] if k in 'ij' else ev[x] for k, x in ext.items())
                closest = min(closest, float(abs(den).min()))
                if closest <= gap_tol:
                    raise ValueError(f'singular Dyall denominator in {name}')
                lower = float(den.min())
                gap = min(gap, lower)
                if lower < 0.:
                    count_neg += int(xp.count_nonzero(den < 0.))
                outer = {k: x+n for k, x in ext.items()}
                values = []
                for ops, slot in zip(channels, slots):
                    idx = {**outer, **slot}
                    values.append((h if len(ops) == 2 else g)[tuple(idx[k] for k in ops)])
                v = w @ xp.concatenate(values, axis=0)
                energy -= xp.sum(v*v/den)
        eclass[name], gaps[name], dimensions[name] = float(energy), gap, dim
        absolute[name], negative[name] = closest, count_neg
    return eclass, gaps, dimensions, absolute, negative


def _orbitals(mf, mo, nd, pattern, stationarity_tol):
    """Rebuild CSF energy and gradient. Diagonalize the inactive Fock blocks."""
    xp = array_module(mo)
    c = real_array(xp, mo, 'orbitals').copy()
    nmo = c.shape[1]
    if not xp.allclose(c.T @ xp.asarray(mf.get_ovlp()) @ c, xp.eye(nmo),
                       rtol=0., atol=1.e-8):
        raise ValueError('nonorthonormal CSF orbitals')
    runs, (_, beta) = csf_rohf.coupling(pattern)
    edges = np.cumsum([nd, *(k for k, _ in runs)])
    shells = [slice(i, j) for i, j in zip(edges, edges[1:])]
    dm = xp.stack([c[:, s] @ c[:, s].T for s in [slice(nd), *shells]])
    j, k = (xp.asarray(z) for z in mf.get_jk(mf.mol, dm, hermi=1))
    h = xp.asarray(mf.get_hcore())
    heff = h+2*j[0]-k[0]
    fock = heff+j[1:].sum(0)-.5*k[1:].sum(0)
    ecore = float(mf.energy_nuc())+float(xp.sum(dm[0]*(h+heff)))
    f = heff+j[1:].sum(0)-.5*xp.einsum('ab,bpq->apq', xp.asarray(beta), k[1:])
    eref = ecore+.5*float(xp.sum(dm[1:]*(heff+f)))
    grad = xp.zeros((nmo, nmo))
    grad[:, :nd] = 2*c.T @ fock @ c[:, :nd]
    for s, field in zip(shells, f):
        grad[:, s] = c.T @ field @ c[:, s]
    residual = 2*float(abs(grad-grad.T).max())
    if not residual <= stationarity_tol:
        raise ValueError(f'nonstationary CSF orbitals, gradient residual {residual:.3g}')
    levels = []
    for part in (slice(nd), slice(edges[-1], None)):
        block = c[:, part]
        if block.shape[1]:
            e, u = xp.linalg.eigh(block.T @ fock @ block)
            c[:, part] = block @ u
            levels.append(e)
        else:
            levels.append(xp.empty(0))
    return c, heff, ecore, eref, residual, *levels


def _integrals(mf, c, heff, nd, n, nfrozen, auxbasis):
    """Transform (pq|rs) for p,r active or virtual, q,s active or closed."""
    xp = array_module(c)
    p = c[:, nd:]
    q = xp.hstack((c[:, nd:nd+n], c[:, nfrozen:nd]))
    h = p.T @ heff @ q
    if auxbasis is None:
        eris = ao2mo.general(mf.mol, (host(p), host(q))*2, compact=False,
                             max_memory=mf.max_memory)
    elif xp is np:
        fitting = df.DF(mf.mol, auxbasis=auxbasis)
        fitting.max_memory = mf.max_memory
        eris = fitting.ao2mo((p, q)*2, compact=False)
    else:
        from .casscf_gpu import GPUDF
        factors = GPUDF(mf.mol, auxbasis).lmo(p, q).reshape(h.size, -1)
        eris = factors @ factors.T
    return h, xp.asarray(eris).reshape(h.shape*2)


def _memory(pattern, nc, nv, batch_size):
    """Estimate dense matrix and amplitude work in MB before allocating it."""
    n, na, nb = len(pattern), pattern.count('+'), pattern.count('-')

    def size(holes, particles):
        m = n+holes+particles
        return comb(m, na+holes)*comb(m, nb+holes)

    # Active Hamiltonians (each spectator spin sector), determinant
    # columns, reduced SVD and external work arrays. Integral libraries
    # maintain additional buffers under their own memory policies.
    matrices = sum((comb(n, a)*comb(n, b))**2
                   for a in range(max(0, na-2), min(n, na+2)+1)
                   for b in range(max(0, nb-2), min(n, nb+2)+1)
                   if abs(a-na)+abs(b-nb) <= 2)
    cols = [size(0, 0)*(1+n*n+n**4)]
    batch = [max(nc*nc*nv, min(batch_size, (nc*nv)**2))]
    if nc or nv:
        cols += [max(size(0, 1), size(1, 0))*(n+n**3),
                 max(size(0, 2), size(2, 0))*n*n]
        batch += [min(batch_size, max(nc, nv))*(n+n**3),
                  min(batch_size, max(nc, nv)**2)*n*n]
    if nc and nv:
        cols += [max(size(1, 2), size(2, 1))*2*n, size(1, 1)*(1+2*n*n)]
        batch += [min(batch_size, nc*nv)*(1+2*n*n),
                  min(batch_size, nc*nv*max(nc, nv))*2*n]
    return 8.e-6*(2*((nc+n)*(nv+n))**2+matrices+6*max(cols)+6*max(batch))


def kernel(mf, reference, *, nfrozen=0, cisd_thresh=.9, cisd_density=False,
           cisd_fallback='error', auxbasis=None, metric_thresh=1.e-10,
           gap_tol=1.e-10, stationarity_tol=1.e-5, batch_size=16384, internal='cisd',
           projector='auto', cisd_root=None):
    """CSF-ROPT2 on a stationary result of ``csf_rohf.scf``.

    ``nfrozen`` removes the lowest closed Fock levels from external
    excitations. ``auxbasis`` selects RI for the two-electron integral
    transformation only. ``cisd_thresh`` is the minimum squared overlap
    with the CSF for root selection. If it fails, ``cisd_fallback='lowest'``
    opts into a warning and the lowest CISD root. ``cisd_density=True``
    uses that internal state in the eight external interaction classes.
    ``cisd_root`` explicitly selects an isolated zero-based root in energy
    order. It still has to pass ``cisd_thresh``. The default selects by
    maximum CSF weight. Explicit indices and fallback cannot be combined.

    ``internal='cepa0'`` solves the unshifted CEPA(0) projected amplitude
    equations. It uses the CSF density for all external classes. See
    docs/M5_CSF_ROPT2.md for differences from ORCA 7.0.0 DoCEPA.

    ``projector='auto'`` uses sparse Hamiltonian products from seven singly
    occupied orbitals. It orthogonalizes by occupation for a single CSF and
    jointly over allowed spectator sectors for a CISD density. ``'dense'``
    retains the full determinant algorithm. ``'sparse'`` requests the sparse
    algorithm explicitly.

    Energies and denominators are in hartree. ``e_internal`` is the CISD
    or CEPA(0) correction. ``e_ext`` sums ``e_class``. ``cisd_energies`` gives
    the root shifts relative to the CSF in the active Hamiltonian.
    ``cisd_weights`` combines degenerate roots at the first root of a group.
    CEPA(0) returns ``e_cepa0``, the unnormalized ``cepa0_first_order``
    correction in the active determinant basis, its ``cepa0_norm2`` and
    the signed spectrum ``cepa0_denominators``. ``min_gap`` covers external
    classes only. ``abs_gaps`` and ``negative_gaps`` give the smallest
    absolute denominator and the negative count in each external class.
    ``frozen_gap`` measures the frozen/correlated closed-shell split.
    The returned orbitals are semicanonical in the closed and virtual blocks.
    """
    csf_rohf._hartree_fock(mf)
    if getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('use an exact CSF reference and pass auxbasis for RI')
    pattern = reference['csf']
    if not isinstance(pattern, str) or set(pattern)-set('+-'):
        raise ValueError('expected the normalized path from csf_rohf.scf')
    n = len(csf_rohf._signs(pattern)[0])
    nd, rem = divmod(mf.mol.nelectron-n, 2)
    if nd < 0 or rem:
        raise ValueError('CSF inconsistent with electron count')
    mo = reference['mo_coeff']
    if mo.ndim != 2 or mo.shape[0] != mf.mol.nao or mo.shape[1] < nd+n:
        raise ValueError('expected restricted orbitals in closed, open, virtual order')
    if not isinstance(nfrozen, Integral) or isinstance(nfrozen, bool) or not 0 <= nfrozen <= nd:
        raise ValueError('nfrozen must count closed orbitals')
    if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if not 0. <= cisd_thresh <= 1. or not 0. < metric_thresh < 1.:
        raise ValueError('invalid CISD or metric threshold')
    if not 0. < gap_tol < np.inf or not 0. < stationarity_tol < np.inf:
        raise ValueError('invalid denominator or stationarity threshold')
    if not isinstance(cisd_density, bool) or cisd_fallback not in ('error', 'lowest'):
        raise ValueError('invalid cisd_density or cisd_fallback option')
    if internal not in ('cisd', 'cepa0'):
        raise ValueError("internal must be 'cisd' or 'cepa0'")
    if internal == 'cepa0' and cisd_density:
        raise ValueError('CEPA(0) is incompatible with cisd_density')
    if cisd_root is not None:
        if (not isinstance(cisd_root, Integral) or isinstance(cisd_root, bool)
                or cisd_root < 0 or internal != 'cisd' or cisd_fallback != 'error'):
            raise ValueError('cisd_root requires a nonnegative CISD index without fallback')
        cisd_root = int(cisd_root)
    if n+3 >= 64:
        raise NotImplementedError('the local determinant strings require fewer than 64 orbitals')
    if projector not in ('auto', 'dense', 'sparse'):
        raise ValueError("projector must be 'auto', 'dense' or 'sparse'")
    if projector == 'auto':
        projector = 'sparse' if n >= 7 else 'dense'
    shape = (pattern, nd-int(nfrozen), mo.shape[1]-nd-n, int(batch_size))
    work = (_csf_projection.memory(*shape, cisd_density) if projector == 'sparse'
            else _memory(*shape))
    if work > mf.max_memory:
        raise MemoryError(f'CSF-ROPT2 workspace estimate {work:.1f} MB exceeds max_memory')
    c, heff, ecore, eref, residual, ec, ev = _orbitals(mf, mo, nd, pattern, stationarity_tol)
    if not abs(eref-reference['e_tot']) < 1.e-7:
        raise ValueError('reference energy inconsistent with orbitals and CSF')
    h, g = _integrals(mf, c, heff, nd, n, nfrozen, auxbasis)
    active = _Active(host(h[:n, :n]), host(g[:n, :n, :n, :n]), pattern, projector)
    ci = active.ci
    if internal == 'cepa0':
        info = active.cepa0(metric_thresh, gap_tol, eref-ecore if auxbasis is not None else None)
        de = info['e_cepa0']
    else:
        energies, weights, root, state, failed = active.internal(
            metric_thresh, cisd_thresh, cisd_fallback, cisd_root)
        # Eq. 3.117 subtracts the actual SCF energy. RI changes the active
        # Hamiltonian and hence the zero of its CISD spectrum. A maximum-spin
        # CSF has no internal correlation step.
        offset = ecore+active.e0-eref if auxbasis is not None and '-' in pattern else 0.
        de = float(energies[root])+offset
        info = dict(e_cisd=de, cisd_weight=float(weights[root]), cisd_dimension=len(weights),
                    cisd_ci=state, cisd_root=root, cisd_weights=weights, cisd_energies=energies,
                    cisd_offset=offset, cisd_fallback_used=failed, cisd_fixed=cisd_root is not None)
        if cisd_density:
            ci = state
    eclass, gaps, dims, absolute, negative = _external(
        active, ci, h, g, ec[nfrozen:], ev, metric_thresh, gap_tol, batch_size)
    frozen_gap = float(ec[nfrozen]-ec[nfrozen-1]) if 0 < nfrozen < nd else np.inf
    eext = sum(eclass.values())
    return dict(e_tot=eref+de+eext, e_ref=eref, e_corr=de+eext, e_ext=eext, internal=internal,
                projector=projector, e_internal=de, e_class=eclass, residual=residual,
                min_gap=min(gaps.values()), gaps=gaps, dimensions=dims, mo_coeff=c,
                abs_gaps=absolute, negative_gaps=negative, frozen_gap=frozen_gap, **info)
