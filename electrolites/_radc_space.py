"""Independent coordinates and the spatial spin metric of restricted ADC(2)."""
from copy import copy
from types import SimpleNamespace

import numpy as np

from ._population import array_module


class _Space:
    """Orthonormal doublet IP or singlet EE coordinates for selected holes or particles.

    B inserts the selected rows and for EE symmetrizes (ia) <-> (jb).
    In these coordinates the doubles metric G is 2-Pij (IP) or 1-Pab/2
    (EE). Expand with B G^(-1/2), reduce with G^(1/2) B.T. The two
    operations are inverses on the retained physical subspace.
    """
    def __init__(self, kind, selected, nv, include_double_core):
        self.xp = np
        no = len(selected)
        both = np.logical_or if include_double_core else np.logical_xor
        keep = both(selected[:, None], selected[None, :])
        self.full = no + nv*no**2 if kind == 'ip' else no*nv + (no*nv)**2
        index = np.int32 if self.full <= np.iinfo(np.int32).max else np.int64
        if kind == 'ip':
            self.singles = np.flatnonzero(selected)
            i, j = np.nonzero(keep)
            ij = (i*no+j).astype(index)
            rows = np.arange(nv, dtype=index)[:, None]
            first = (no + rows*no**2 + ij).ravel()
            rank = np.empty(keep.shape, dtype=index)
            rank[i, j] = np.arange(len(i), dtype=index)
            self.exchange = (rows*len(i) + rank[j, i]).ravel()
            self.mirror = None
            plus, minus = 1., 3.
        else:
            self.singles = np.flatnonzero(np.repeat(selected, nv))
            # One representative per (ijab, jiba) orbit. Generate each
            # occupied pair separately to avoid four full arrays of
            # unraveled indices and a binary search on all doubles.
            pairs = np.argwhere(np.tril(keep))
            ndiag = int(keep.trace())
            m = (len(pairs)-ndiag)*nv**2 + ndiag*nv*(nv+1)//2
            first = np.empty(m, dtype=index)
            self.exchange = np.empty_like(first)
            self.mirror = np.empty_like(first)
            self.mult = np.full(m, np.sqrt(2.))
            all_ab = np.arange(nv*nv, dtype=index)
            all_ba = all_ab.reshape(nv, nv).T.ravel()
            tri = all_ab[all_ab >= all_ba]
            start = 0
            for i, j in pairs.tolist():
                ab = tri if i == j else all_ab
                ba = all_ba[tri] if i == j else all_ba
                span = slice(start, start+len(ab))
                first[span] = no*nv+(i*no+j)*nv**2+ab
                self.mirror[span] = no*nv+(j*no+i)*nv**2+ba
                if i == j:
                    self.mult[span][ab == ba] = 1.
                    self.exchange[span] = start+all_ab[:len(ab)]
                else:
                    self.exchange[span] = start+ba
                start += len(ab)
            plus, minus = .5, 1.5
        self.first = first
        self.size = len(self.singles) + len(first)
        self.plus, self.minus = np.sqrt(plus), np.sqrt(minus)

    @classmethod
    def valence(cls, sector, no, nv):
        """All singlet or doublet ISR configurations with no core projection."""
        if sector == 'ea':
            # EA uses (i, a, b) instead of IP's (a, i, j), with the same
            # exchange of the last two axes in the charged doublet metric.
            return cls('ip', np.ones(nv, dtype=bool), no, True)
        if sector not in ('ip', 'ee'):
            raise ValueError('expected ee, ip or ea')
        return cls(sector, np.ones(no, dtype=bool), nv, True)

    def device(self):
        import cupy as cp
        result = copy(self)
        result.xp = cp
        for name, array in vars(self).items():
            if isinstance(array, np.ndarray):
                setattr(result, name, cp.asarray(array))
        return result

    def _mix(self, doubles, even, odd):
        return (.5*(even + odd))*doubles + (.5*(even - odd))*doubles[self.exchange]

    def expand(self, vector):
        n = len(self.singles)
        out = self.xp.zeros(self.full)
        out[self.singles] = vector[:n]
        pairs = self._mix(vector[n:], 1./self.plus, 1./self.minus)
        if self.mirror is not None:
            pairs /= self.mult
            out[self.mirror] = pairs
        out[self.first] = pairs
        return out

    def reduce(self, full):
        pairs = full[self.first]
        if self.mirror is not None:
            pairs = .5*self.mult*(pairs + full[self.mirror])
        return self.xp.concatenate((full[self.singles], self._mix(pairs, self.plus, self.minus)))

    def projected_residual(self, vector, error):
        """Require P u = u and return only the retained rows of (M - E) u."""
        # An exact eigenvector of PMP can have nonzero omitted rows of M u.
        if not float(self.xp.linalg.norm(vector-self.expand(self.reduce(vector)))) <= 1.e-8:
            raise ValueError('vector outside the selected CVS space')
        return self.reduce(error)


class _Core:
    """Selected-hole RHF projector and MP amplitudes on either backend."""

    def _select_core(self, ncvs, core, correlate_core, include_double_core):
        self._selector = self.ncvs = ncvs
        self._core = core
        self._correlate_core = bool(correlate_core)
        self._include_double_core = bool(include_double_core)
        selected = np.zeros(len(self.mo_occ), dtype=bool)
        selected[list(core)] = True
        selected = selected[self.get_frozen_mask()][:self._nocc]
        self._holes = np.flatnonzero(selected)
        self._space = _Space(self._kind, selected, self._nvir, self.include_double_core)

    @property
    def core_orbitals(self):
        """Original occupied spatial MO indices, in ascending order."""
        return self._core

    @property
    def correlate_core(self):
        return self._correlate_core

    @property
    def include_double_core(self):
        return self._include_double_core

    @property
    def dimension(self):
        """Number of independent physical configurations after projection."""
        return self._space.size

    @property
    def configuration_indices(self):
        """All permitted rows of the full restricted vector, including EE partners."""
        s = self._space
        pairs = s.first if s.mirror is None else np.union1d(s.first, s.mirror)
        return np.concatenate((s.singles, pairs))

    def compute_amplitudes(self, eris):
        if self.correlate_core:
            return super().compute_amplitudes(eris)
        # Canonical MP1 doubles have exactly two occupied endpoints.
        # Mask the driving term privately before the MP2 contractions.
        keep = SimpleNamespace(**vars(eris))
        xp = array_module(eris.ovvo)
        core = xp.asarray(self._holes)
        keep.ovvo = eris.ovvo[:].copy()
        keep.ovvo[core] = 0.
        keep.ovvo[..., core] = 0.
        t1, t2, ladder = super().compute_amplitudes(keep)
        if t1[0] is not None:
            t1[0][core] = 0.
        if t2[1] is not None:
            # Out-of-core PySCF datasets need basic slices to broadcast.
            for rows in self._holes if xp is np else (core,):
                t2[1][rows] = 0.
                t2[1][:, rows] = 0.
        return t1, t2, ladder
