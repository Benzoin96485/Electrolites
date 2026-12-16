"""Reuse half-fitted spatial RI blocks across PNO and TNO projections."""
from collections import OrderedDict
import os

import numpy as np

from . import reverse as ad


class FittedBlocks:
    """A per-response cache of L^-1 (P|ij), (P|iu) and (P|uv).

    Keys include the complete ordered auxiliary and orbital selections.
    Entries are differentiable. The limit bounds the lookup cache only.
    """
    def __init__(self, diagnostics, limit=64 << 20, *, reuse_spatial=False, backend=None):
        self.limit = limit
        self.reuse_spatial = reuse_spatial
        self.blocks = OrderedDict()
        self.stats = diagnostics['fitted_blocks'] = dict(
            builds=0, hits=0, cache_bytes=0, evictions=0, fallbacks=0, spatial_overrides=0)
        self.compact = backend is not None and os.environ.get('DLPNO_OPEN_PROJECT_VJP', '1') == '1'
        # Individual host/device round trips did not pay off on the
        # alkyl pilot. Device projection is an explicit size experiment.
        self.min_elements = None
        threshold = os.environ.get('DLPNO_OPEN_PROJECT_GPU_ELEMENTS')
        if self.compact and backend == 'cupy' and threshold is not None:
            self.min_elements = int(threshold)
            if self.min_elements < 0:
                raise ValueError('DLPNO_OPEN_PROJECT_GPU_ELEMENTS must be nonnegative')
        self.stats.update(gpu_vv=0, host_vv=0, projected_vv=0, projected_ov=0)

    def _project_first(self, state, p, spatial, projected):
        if spatial <= 2*projected:
            return False
        # A ring requests many projections of the same spatial block.
        # Keep room for other entries and avoid full PAO solves on large domains.
        if self.reuse_spatial and 8*len(state.ribfs[p])*spatial <= min(8 << 20, self.limit//8):
            self.stats['spatial_overrides'] += 1
            return False
        self.stats['fallbacks'] += 1
        return True

    def get(self, state, kind, p, i, j):
        aux = state.ribfs[p]
        key = kind, tuple(aux), tuple(i), tuple(j)
        cache = self.blocks
        if key in cache:
            self.stats['hits'] += 1
            cache.move_to_end(key)
            return cache[key]
        from .open_ri import OpenRISelection
        source = getattr(state, kind)
        selection = np.ix_(aux, np.asarray(i), np.asarray(j))
        if isinstance(source, OpenRISelection):
            block = source.read(selection, state._halfL(p))
        else:
            block = state._half(p, source[selection])
        self.stats['builds'] += 1
        size = ad.primal(block).nbytes
        if size <= self.limit:
            while self.stats['cache_bytes']+size > self.limit:
                self.stats['cache_bytes'] -= ad.primal(cache.popitem(last=False)[1]).nbytes
                self.stats['evictions'] += 1
            self.stats['cache_bytes'] += size
            cache[key] = block
        return block

    def vv(self, state, p, q, r, *, weights=None):
        if weights is not None and not self.compact:
            raise ValueError('Weighted ring projection requires compact fitted blocks')
        u, v = state.pao[q], state.pao[r]
        i, j = state._somos(q), state._somos(r)
        # Keep the existing projected solve for strongly compressed spaces.
        project = self._project_first(state, p, (len(u)+len(i))*(len(v)+len(j)), state.nv(q)*state.nv(r))
        if project and not self.compact:
            return getattr(state, '_reference_vv', state._B_vv)(p, q, r)

        def read(kind, x, y):
            if project:
                return getattr(state, kind)[np.ix_(state.ribfs[p], x, y)]
            return self.get(state, kind, p, x, y)

        vv = read('qab', u, v)
        sv = read('qia', i, v) if len(i) else None
        vs = sv if project and q == r else (read('qia', j, u) if len(j) else None)
        args = (vv, sv, vs, read('qij', i, j) if len(i) and len(j) else None,
                state.Xa[q], state.Xa[r], state.Xb[q], state.Xb[r])
        if self.compact:
            from .open_projection import ring_projection, vv_projection
            self.stats['projected_vv'] += int(project)
            factor = state._halfL(p) if project else None
            window = getattr(state, '_source_window', None)
            if weights is not None:
                return ring_projection(*args, factor, weights, self.stats, window)
            device = self.min_elements is not None and vv.size >= self.min_elements
            block = vv_projection(*args, factor, device=device, stats=self.stats)
            if window is not None and not device and block.size >= 8192:
                width = max(len(u)+len(i), state.nv(q))*max(len(v)+len(j), state.nv(r))
                window.register(block, 8*len(vv)*(10*width+2*len(vv)))
            return block
        return _vv(*args)

    def ov(self, state, p, occ, q):
        u, i = state.pao[q], state._somos(q)
        labels, spin = np.asarray([state.so[k] for k in occ]).T
        spatial, pos = np.unique(labels, return_inverse=True)
        project = self._project_first(state, p, len(spatial)*(len(u)+len(i)), len(occ)*state.nv(q))
        if project and not self.compact:
            return getattr(state, '_reference_ov', state._B_ov)(p, occ, q)
        ib = np.flatnonzero(spin == 1)
        if project:
            self.stats['projected_ov'] += 1
            aux = state.ribfs[p]
            ov = state.qia[np.ix_(aux, spatial, u)]
            occ_somo = state.qij[np.ix_(aux, labels[ib], i)] if len(i) and len(ib) else None
        else:
            ov = self.get(state, 'qia', p, spatial, u)
            occ_somo = self.get(state, 'qij', p, labels[ib], i) if len(i) and len(ib) else None
        if self.compact:
            from .open_projection import ov_projection
            block = ov_projection(ov, occ_somo, state.Xa[q], state.Xb[q], pos, spin,
                                  state._halfL(p) if project else None)
            window = getattr(state, '_source_window', None)
            if window is not None and block.size >= 16384:
                width = len(occ)*max(len(u)+len(i), state.nv(q))
                window.register(block, 8*len(ov)*(8*width+2*len(ov)))
            return block
        return _ov(ov, occ_somo, state.Xa[q], state.Xb[q], pos, spin)

    def oo(self, state, p, occ, columns=None):
        labels, spin = np.asarray([state.so[k] for k in occ]).T
        spatial, pos = np.unique(labels, return_inverse=True)
        if columns is None:
            right, col, other = spatial, pos, spin
        else:
            indices, other = np.asarray([state.so[k] for k in columns]).T
            right, col = np.unique(indices, return_inverse=True)
        block = self.get(state, 'qij', p, spatial, right)
        if (getattr(state, '_spin_ri', False) and isinstance(block, ad.Variable)
                and getattr(state.qij, 'compiled', False)):
            from .open_projection import occupied_projection
            return occupied_projection(block, pos, col, spin, other)
        return block[:, pos[:, None], col] * (spin[:, None] == other)


def _vv(vv, sv, vs, ss, a, c, b, d):
    """Both spin channels share vv. Only beta contains extra SOMO rows."""
    inputs = (vv, sv, vs, ss, a, c, b, d)
    vv, sv, vs, ss, a, c, b, d = map(ad.primal, inputs)
    aux, u, v = vv.shape
    m, n = a.shape[1], c.shape[1]

    def augmented():
        if sv is None and vs is None:
            return vv
        q = np.empty((aux, b.shape[0], d.shape[0]))
        q[:, :u, :v] = vv
        if sv is not None:
            q[:, u:, :v] = sv
        if vs is not None:
            q[:, :u, v:] = vs.transpose(0, 2, 1)
        if ss is not None:
            q[:, u:, v:] = ss
        return q

    value = np.zeros((aux, m+b.shape[1], n+d.shape[1]))
    value[:, :m, :n] = a.T @ vv @ c
    value[:, m:, n:] = b.T @ augmented() @ d

    def pull(x, q, y, z):
        xz = x @ z
        dx = ((q @ y) @ z.transpose(0, 2, 1)).sum(axis=0)
        dy = (q.transpose(0, 2, 1) @ xz).sum(axis=0)
        return dx, xz @ y.T, dy

    def reverse(seed):
        da, dvv, dc = pull(a, vv, c, seed[:, :m, :n])
        db, dq, dd = pull(b, augmented(), d, seed[:, m:, n:])
        dvv += dq[:, :u, :v]
        return (dvv, dq[:, u:, :v], dq[:, :u, v:].transpose(0, 2, 1), dq[:, u:, v:],
                da, dc, db, dd)

    return ad.operation(value, inputs, reverse)


def _ov(ov, occ_somo, a, b, pos, spin):
    inputs = (ov, occ_somo, a, b)
    ov, occ_somo, a, b = map(ad.primal, inputs)
    ia, ib = np.flatnonzero(spin == 0), np.flatnonzero(spin == 1)
    n, u = a.shape[1], ov.shape[2]
    value = np.zeros((len(ov), len(pos), n+b.shape[1]))
    value[:, ia, :n] = ov[:, pos[ia]] @ a
    value[:, ib, n:] = ov[:, pos[ib]] @ b[:u]
    if occ_somo is not None:
        value[:, ib, n:] += occ_somo @ b[u:]

    def reverse(seed):
        dov, db = np.zeros_like(ov), np.zeros_like(b)
        za, zb = seed[:, ia, :n], seed[:, ib, n:]
        # The occupied list contains each spin orbital once. Alpha and
        # beta can refer to the same spatial orbital on separate lines.
        dov[:, pos[ia]] += za @ a.T
        dov[:, pos[ib]] += zb @ b[:u].T
        da = (ov[:, pos[ia]].transpose(0, 2, 1) @ za).sum(axis=0)
        db[:u] = (ov[:, pos[ib]].transpose(0, 2, 1) @ zb).sum(axis=0)
        if occ_somo is not None:
            db[u:] = (occ_somo.transpose(0, 2, 1) @ zb).sum(axis=0)
        return dov, (zb @ b[u:].T if occ_somo is not None else None), da, db

    return ad.operation(value, inputs, reverse)
