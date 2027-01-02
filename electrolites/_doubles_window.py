"""Orbital lists and optional singles pair projections for CIS(D) and double hybrids."""

from copy import copy
from dataclasses import dataclass

import numpy as np

from . import _utd
from ._frozen_td import _check_solver
from ._population import array_module, host
from .soc_td import _action_ab, _diagonalize, _reference


def _indices(value, allowed, label):
    if value is None:
        return tuple(map(int, allowed))
    a = host(value)
    if (a.ndim != 1 or not a.size or a.dtype.kind not in 'iu'
            or (isinstance(value, (tuple, list)) and any(
                isinstance(i, (bool, np.bool_)) for i in value))):
        raise ValueError(f'{label} must be a nonempty list of integer MO indices')
    if len(np.unique(a)) != len(a) or not np.isin(a, allowed).all():
        raise ValueError(f'{label} indices must be distinct and in the {label} space')
    return tuple(map(int, a))


@dataclass(frozen=True)
class _Selection:
    """Absolute orbital indices in the requested order for one spin."""
    occupied: tuple
    virtual: tuple

    @property
    def shape(self):
        return len(self.occupied), len(self.virtual)

    @property
    def size(self):
        return len(self.occupied) * len(self.virtual)

    def pairs(self, occ):
        # gen_vind packs by occupation, in increasing MO order within
        # each sector. An absolute MO number is not a packed pair index.
        i = np.searchsorted(np.flatnonzero(occ), self.occupied)
        v = np.flatnonzero(occ == 0)
        a = np.searchsorted(v, self.virtual)
        return (i[:, None] * len(v) + a).ravel()


def _spins(indices, label):
    if indices is None:
        return (None, None)
    if not isinstance(indices, (tuple, list)) or len(indices) != 2:
        raise ValueError(f'unrestricted {label} must be an (alpha, beta) pair of lists')
    return indices


def _pair_indices(windows, pair_mask):
    """Local, row-major positions in the rectangular spin blocks."""
    if pair_mask is None:
        return None
    masks = (pair_mask,) if len(windows) == 1 else _spins(pair_mask, 'pair_mask')
    if all(mask is None for mask in masks):
        return None
    blocks = []
    for w, mask in zip(windows, masks):
        if mask is None:
            blocks.append(np.ones(w.size, dtype=bool))
            continue
        msg = f'pair_mask must be a boolean matrix of shape {w.shape} in orbital list order'
        try:
            m = host(mask)
        except (TypeError, ValueError) as exc:
            raise ValueError(msg) from exc
        if m.dtype.kind != 'b' or m.shape != w.shape:
            raise ValueError(msg)
        blocks.append(m.ravel())
    indices = np.flatnonzero(np.concatenate(blocks))
    if not len(indices):
        raise ValueError('pair_mask must retain at least one single excitation')
    return indices


def _orthogonal(rows, basis, threshold, xp):
    """Get an orthonormal row span, removing previously visited directions."""
    norm = xp.linalg.norm(rows, axis=1)
    keep = norm > 1e-15
    rows = rows[keep] / norm[keep, None]
    if not len(rows):
        return rows
    for _ in range(2):
        rows -= (rows @ basis.T) @ basis
    # Use a thin SVD to discard nearly parallel residuals, e.g. for X
    # and Y of an almost pure single excitation. Reproject small singular
    # vectors before accepting them in a subsequent Ritz calculation.
    _, s, q = xp.linalg.svd(rows, full_matrices=False)
    q = q[s > max(1e-10, np.sqrt(threshold))]
    q = q[:rows.shape[1] - len(basis)]
    if len(q):
        q -= (q @ basis.T) @ basis
        q = xp.linalg.qr(q.T, mode='reduced')[0].T
    return q


def _iterate(td, action, gap, tda, xp):
    """Block Davidson with a common spatial basis for X and Y."""
    size, count = len(gap), td.nstates
    # Keep all trial directions even when the first few rows in the
    # requested orbital order belong to a high-energy or decoupled sector.
    nseed = min(size, max(6, 2*count+2))
    new = xp.zeros((nseed, size))
    new[xp.arange(nseed), xp.argsort(gap)[:nseed]] = 1.
    if size > nseed:
        # A response block may not be connected to any low-gap pair.
        # A few distributed probes also excite such sectors.
        rng = xp.random.RandomState(4721)
        probe = rng.standard_normal((min(count+1, 4), size))
        new = xp.vstack((new, _orthogonal(probe, new, td.lindep, xp)))
    capacity = min(size, max(64, 12*count))
    basis = va = vb = xp.empty((0, size))
    for _ in range(td.max_cycle):
        if not len(new):
            break
        # action([V, 0]) gives [VA, -VB] for real symmetric A and B.
        z = action(new if tda else xp.hstack((new, xp.zeros_like(new))))
        basis = xp.vstack((basis, new))
        va = xp.vstack((va, z[:, :size]))
        if not tda:
            vb = xp.vstack((vb, -z[:, size:]))
        e, x, y = _diagonalize(va @ basis.T, None if tda else vb @ basis.T,
                               tda, count, xp, td.conv_tol)
        x = x.T
        rx = x @ va - e[:, None]*(x @ basis)
        if tda:
            norm = xp.linalg.norm(rx, axis=1)
        else:
            y = y.T
            rx += y @ vb
            ry = x @ vb + y @ va + e[:, None]*(y @ basis)
            norm = xp.sqrt(xp.sum(rx*rx + ry*ry, axis=1))
        todo = norm >= td.conv_tol
        if bool(xp.all(xp.isfinite(norm) & ~todo)):
            return e, x @ basis, None if tda else y @ basis
        if len(basis) == size or not bool(xp.isfinite(norm).all()):
            break
        shift = e[todo, None]
        d = gap - shift
        trial = rx[todo] / xp.where(abs(d) < .01, xp.where(d < 0, -.01, .01), d)
        if not tda:
            trial = xp.vstack((trial, ry[todo] / (gap + shift)))
        if len(basis) + len(trial) > capacity and capacity < size:
            q = _orthogonal(x if tda else xp.vstack((x, y)), basis[:0, :len(basis)],
                            td.lindep, xp)
            basis, va = q @ basis, q @ va
            if not tda:
                vb = q @ vb
        new = _orthogonal(trial, basis, td.lindep, xp)
    raise RuntimeError('active response failed to converge all requested roots')


class _SelectedResponse:
    """Projected response with rectangular amplitudes for the doubles sums."""

    def __init__(self, td, windows, tda, occ, pair_mask):
        self._td, self._scf, self.mol = copy(td), td._scf, td.mol
        self.nstates = td.nstates
        self._windows, self._tda = windows, tda
        if len(windows) == 1:
            self.singlet = td.singlet
        self._occ = occ.copy()
        offset = 0
        indices = []
        for w, o in zip(windows, occ):
            indices.append(offset + w.pairs(o))
            n = np.count_nonzero(o)
            offset += n*(len(o)-n)
        # Parent positions drive gen_vind. Local positions pack amplitudes
        # in the user's (possibly permuted and unequal) orbital lists.
        pairs = np.concatenate(indices)
        self._nfull = offset
        self._nrect = len(pairs)
        self._local = _pair_indices(windows, pair_mask)
        self._pairs = pairs if self._local is None else pairs[self._local]

    @property
    def occupied(self):
        items = tuple(w.occupied for w in self._windows)
        return items[0] if len(items) == 1 else items

    @property
    def virtual(self):
        items = tuple(w.virtual for w in self._windows)
        return items[0] if len(items) == 1 else items

    @property
    def pair_count(self):
        """Number of selected single excitations, summed over spin blocks."""
        return len(self._pairs)

    @property
    def pair_mask(self):
        """Effective masks in list order, as detached NumPy arrays or None."""
        if self._local is None:
            return None
        mask = np.zeros(self._nrect, dtype=bool)
        mask[self._local] = True
        return self._split(mask)

    def _split(self, row):
        w = self._windows[0]
        if len(self._windows) == 1:
            return row.reshape(w.shape)
        return row[:w.size].reshape(w.shape), row[w.size:].reshape(self._windows[1].shape)

    def _expand(self, rows, xp):
        if self._local is None or self.pair_count == self._nrect:
            return rows
        out = xp.zeros((len(rows), self._nrect), dtype=rows.dtype)
        out[:, xp.asarray(self._local)] = rows
        return out

    def pack(self, rows):
        """Pack rectangular X (or X then Y) rows for the selected gen_vind.

        Within each of X and Y, flatten by occupied then virtual position
        and concatenate alpha before beta. Excluded entries must be zero.
        """
        xp = array_module(self._scf.mo_coeff[0])
        rows = xp.asarray(rows)
        blocks = 1 if self._tda else 2
        if rows.ndim != 2 or rows.shape[1] != blocks*self._nrect:
            raise ValueError('expected rectangular X or X,Y response rows')
        if self._local is None or self.pair_count == self._nrect:
            return rows
        z = rows.reshape(len(rows), blocks, self._nrect)
        excluded = np.ones(self._nrect, dtype=bool)
        excluded[self._local] = False
        if bool(xp.any(z[:, :, xp.asarray(np.flatnonzero(excluded))] != 0)):
            raise ValueError('nonzero amplitude outside pair_mask')
        return z[:, :, xp.asarray(self._local)].reshape(len(rows), blocks*self.pair_count)

    def gen_vind(self):
        """Action and diagonal in the compact list of retained pairs."""
        if not np.array_equal(self._occ, np.atleast_2d(host(self._scf.mo_occ))):
            raise ValueError('reference occupations changed after the orbital selection')
        td = copy(self._td)
        if len(self._windows) == 1:
            td.singlet = self.singlet
        action, diag = td.gen_vind()
        xp = array_module(diag)
        idx = xp.asarray(self._pairs)
        blocks = 1 if self._tda else 2
        if blocks == 2:
            idx = xp.concatenate((idx, self._nfull+idx))

        def projected(z):
            z = xp.asarray(z)
            if self._local is not None and (z.ndim not in (1, 2) or z.shape[-1] != len(idx)):
                raise ValueError('expected compact response vectors for the selected pairs')
            z = z.reshape(-1, len(idx))
            full = xp.zeros((len(z), blocks*self._nfull), dtype=z.dtype)
            full[:, idx] = z
            return action(full)[:, idx]

        return projected, diag.ravel()[idx]

    def solve(self, solver):
        td, size = self._td, len(self._pairs)
        _check_solver(td, size, solver)
        if solver == 'auto':
            solver = 'dense' if size <= 512 else 'iterative'
        self.solver_used = solver
        action, diag = self.gen_vind()
        xp = array_module(diag)
        if not bool(xp.all(xp.isfinite(diag[:size]) & (diag[:size] > 0))):
            raise ValueError('a positive reference orbital gap is required')
        tda = self._tda
        if solver == 'dense':
            a, b = _action_ab(action, size, tda, xp)
            e, x, y = _diagonalize(a, b, tda, td.nstates, xp, td.conv_tol)
            x, y = x.T, None if tda else y.T
        else:
            e, x, y = _iterate(td, action, diag[:size], tda, xp)
        self.e, self.converged = host(e), np.ones(td.nstates, dtype=bool)
        if not np.isfinite(self.e).all() or np.any(self.e <= 0):
            raise ValueError('nonpositive excitation energy')
        metric = xp.sum(x*x, axis=1) if tda else xp.sum(x*x-y*y, axis=1)
        if not bool(xp.all(xp.isfinite(metric) & (metric > 0))):
            raise ValueError('nonpositive active response metric')
        restricted = len(self._windows) == 1
        norm = xp.sqrt((.5 if restricted else 1.) / metric)[:, None]
        x, y = x*norm, None if tda else y*norm

        x = self._expand(x, xp)
        if not tda:
            y = self._expand(y, xp)
        zero = 0 if restricted else (0, 0)
        self.xy = [(self._split(x[i]), zero if tda else self._split(y[i])) for i in range(len(e))]
        return self


def solve_window(td, *, occupied=None, virtual=None, pair_mask=None, solver='auto'):
    """Solve TDA or full X/Y response for arbitrary canonical orbital indices.

    Pass a fresh unfrozen response. Indices are absolute zero-based MO
    numbers, including the virtual ones. Restricted selections are lists,
    e.g. `occupied=[1, 3], virtual=[5, 7]`. For unrestricted references
    supply an (alpha, beta) pair of lists for each keyword. None keeps all
    orbitals of that type or spin. Each occupied and virtual space must
    contain at least one orbital. The order is preserved in `xy`.

    Optionally pass a boolean pair_mask with shape (nocc, nvir) in the
    order of the selected lists. For unrestricted references pass two
    masks (alpha, beta), with None retaining every pair of that spin.
    Only True pairs enter the X and Y response. Excluded amplitudes in xy
    are zero. The doubles sums still span the entire orbital lists.

    The full ground-state density is retained. Use `cis_d.analyze` or
    `dh_td.analyze` on this result to restrict the doubles denominators,
    RI factors and amplitudes to the very same orbitals. Auto chooses
    dense diagonalization through 512 active pairs, otherwise iteration.
    """
    return _solve_window(td, occupied, virtual, pair_mask, solver)


def _solve_window(td, occupied, virtual, pair_mask, solver, *, solvent=False, scalar_ecp=False):
    """Share projected actions with the gradient and population drivers."""
    mf = td._scf
    frozen = getattr(td, 'frozen', None)
    if td.xy is not None or (frozen is not None and not
                             (isinstance(frozen, (int, np.integer)) and frozen == 0)):
        raise ValueError('pass a fresh response without a pre-existing frozen space')
    if (getattr(td, 'wfnsym', None) is not None
            or (not solvent and getattr(td, 'with_solvent', None) is not None)
            or hasattr(td.mol, 'lattice_vectors')):
        raise NotImplementedError('molecular response in vacuum without symmetry selection required')
    occ = host(mf.mo_occ)
    if occ.ndim == 2:
        parent = td
        if solvent:
            from . import _tda_cpcm, _td_response
            parent, _ = _tda_cpcm.prepare(td, unrestricted=True)
            _td_response._check_environment(parent)
        _, _, tda = _utd.reference(parent, scalar_ecp=scalar_ecp)
        occupied, virtual = _spins(occupied, 'occupied'), _spins(virtual, 'virtual')
    else:
        _reference(mf, solvent=solvent, scalar_ecp=scalar_ecp)
        if array_module(mf.mo_coeff) is np:
            from pyscf.tdscf import rhf, rks
        else:
            from gpu4pyscf.tdscf import rhf, rks
        if (not isinstance(td.singlet, (bool, np.bool_)) or isinstance(td, rks.CasidaTDDFT)
                or not isinstance(td, (rhf.TDA, rhf.TDHF))):
            raise NotImplementedError('use singlet or triplet TDA or full X,Y response')
        tda = isinstance(td, rhf.TDA)
        occ, occupied, virtual = occ[None, :], (occupied,), (virtual,)
    if array_module(mf.mo_coeff[0]) is not np and isinstance(getattr(mf, 'xc', None), str):
        from .xc_omega import check_device
        check_device(mf._numint, mf.xc, int(len(occ) == 2))
    windows = tuple(_Selection(_indices(i, np.flatnonzero(o), 'occupied'),
                               _indices(a, np.flatnonzero(o == 0), 'virtual'))
                    for i, a, o in zip(occupied, virtual, occ))
    return _SelectedResponse(td, windows, tda, occ, pair_mask).solve(solver)
