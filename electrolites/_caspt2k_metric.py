"""Retained-space response to Fock canonicalization at fixed CAS CI.

For an unscaled overlap cutoff, orthogonal transformations of raw
functions preserve the retained physical span. The repeated external
indices of B, E, F and G use different coordinates from distinct pairs.
B and F also store only the lower active triangle for repeated indices.
"""
import numpy as np

from electrolites import caspt2_gpu as C
from electrolites._population import host


def _blocks(pt):
    """Model matrices of positive directions removed by the unscaled cutoff."""
    n = pt.mc.ncas
    threshold, scaled, diagonal = pt._lindep()
    if scaled or diagonal:
        raise ValueError('use fixed_space=True for a scaled or diagonally screened metric')
    groups = {}
    for cls in 'BEFG':
        if cls not in pt._block_cache:
            continue
        models = {s.name: s for s in C._subcases(cls, n, *C._MODEL[cls])}
        rows, needed = [], False
        for j, s in enumerate(pt._subs):
            if s.cls != cls:
                continue
            model = models[s.name]
            idx = np.concatenate([g[1][:, 0] for g in model.groups])
            metric, block = (m[cls, cls][np.ix_(idx, idx)] for m in pt._block_cache[cls])
            tr, _ = pt._raw_transform(s, n)
            gram = tr @ metric @ tr.T
            w, u = np.linalg.eigh(.5*(gram+gram.T))
            if C._at_cutoff(w, threshold):
                raise ValueError(f'{s.name} metric is on the rank cutoff')
            keep = w > threshold
            if keep.sum() != s.rank:
                raise ArithmeticError(f'inconsistent rank of {s.name}')
            if np.any(w[~keep] > 1.e-12):
                needed = True
            rows.append((j, metric, block, tr, w, u, keep))
        if needed:
            groups[cls] = rows
    return groups


def _active_rotation(metric, tr, w, u, keep, x, residual):
    """Pull back a rotated (t,u) pair and the selected Gram eigenspace."""
    # Forward rotation K gives dS = K.T S + S K and direct motion K x.
    a, b = u[:, keep], u[:, ~keep]
    gap = w[keep][None, :] - w[~keep, None]
    cross = ((tr.T @ b).T @ residual) @ (a.T @ tr @ x).T / gap
    ds = tr.T @ b @ cross @ a.T @ tr
    dk = residual @ x.T + metric @ (ds+ds.T)
    # K = omega (x) I + I (x) omega
    n = int(np.sqrt(len(metric)))
    dk = dk.reshape((n,)*4)
    return np.einsum('ipjp->ij', dk) + np.einsum('pipj->ij', dk)


def _fock_derivative(torque, eps):
    """Convert 2 <torque, omega> into a symmetric Fock derivative."""
    gaps = eps[None, :] - eps[:, None]
    tied = abs(gaps) < 1.e-5
    rhs = torque-torque.T
    if np.any(abs(rhs[tied]) > 1.e-11):
        raise ValueError('degenerate canonical axes at a truncated metric, use fixed_space=True')
    return np.divide(rhs, gaps, out=np.zeros_like(rhs), where=~tied)


class MetricResponse:
    """Contributions 2 <residual|(d retained basis) amplitudes>."""

    def __init__(self, pt, fixed_space):
        self.pt = pt
        self.groups = {} if fixed_space else _blocks(pt)
        self.torque = {s: np.zeros((n, n)) for s, n in pt._data.dims.items()}

    def add(self, raw, weight, coupled, linear):
        pt, dims = self.pt, self.pt._data.dims
        for p, rows in self.groups.items():
            # Raw unprojected interclass action and reference term.
            rhs = pt._V[p].copy() if linear else pt.xp.zeros_like(raw[p])
            if coupled:
                for q, xq in raw.items():
                    if p == q or not xq.size:
                        continue
                    terms = C._fock_terms(p, q)
                    if terms:
                        C.M.contract_terms(terms, C._free(p, 'b'), pt._data,
                                           [(C._free(q, 'k'), xq.reshape(C._shape(q, dims)))],
                                           rhs.reshape(C._shape(p, dims)))
            outer = {p: pt.xp.zeros_like(rhs)}
            for j, metric, block, tr, w, u, keep in rows:
                sub = pt._subs[j]
                basis = host(sub.W)
                x = host(pt._gather(raw, sub))
                r = host(pt._gather({p: rhs}, sub)) + block @ x
                # Only motion normal to the retained physical basis matters.
                # The external orbital energy times S x cancels here too.
                r -= metric @ basis @ (basis.T @ r)
                if sub.name in ('B diag', 'F diag'):
                    self.torque['a'] += weight * _active_rotation(metric, tr, w, u, keep, x, r)
                pt._scatter(outer, sub, pt.xp.asarray(r))

            # Complete the exchanged *residual* for the unused partner of
            # each sorted pair. Amplitudes are stored only on the original.
            shape = C._shape(p, dims)
            r, x = host(outer[p]).reshape(shape), host(raw[p]).reshape(shape)
            if p in ('B', 'F'):
                if p == 'B':
                    i, j = np.triu_indices(dims['c'], 1)
                    r[:, :, j, i] = r.swapaxes(0, 1)[:, :, i, j]
                else:
                    i, j = np.triu_indices(dims['v'], 1)
                    r[j, :, i, :] = r[i, :, j, :].swapaxes(1, 2)
            space = 'c' if p in ('B', 'E') else 'v'
            for k, (_, s) in enumerate(C._free(p, '')):
                if s == space:
                    a, b = (np.moveaxis(y, k, 0).reshape(dims[s], -1) for y in (r, x))
                    self.torque[s] += weight * (a @ b.T)

    def apply(self, derivative):
        for s, eps in zip('cav', self.pt._eps):
            start = self.pt._data.off[s]
            sl = slice(start, start+len(eps))
            derivative[sl, sl] += _fock_derivative(self.torque[s], eps)
