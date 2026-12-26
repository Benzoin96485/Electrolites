"""Stream (i,j,a,b) tensors over one occupied label.

All tensors here have the simultaneous exchange symmetry ijab = jiba.
Only one row or column is materialized at a time. There is deliberately
no implicit conversion to a four-index array.
"""
import numpy as np


def _at(axis, i):
    return (slice(None),)*axis+(i,) if axis else i


class Panels:
    def __init__(self, n, make, *, cache=False):
        self.n, self.make = n, make
        self.cache, self._last, self._data = cache, None, None

    def row(self, i):
        if i == self._last:
            return self._data
        x = self.make(i)
        if self.cache:
            self._data, self._last = x, i
        return x

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return self.row(key)
        i, j = key
        if i == slice(None):
            return self.row(j).swapaxes(1, 2)
        return self.row(i)[j]


def contract(expr, args):
    """Split a binary contraction on a shared occupied index.

    When the label is reduced, accumulate. When it survives, place the
    result in the corresponding output slice. Summations over distinct
    occupied pairs (e.g. Woooo) fix one index before this call.
    """
    inputs, out = expr.split('->')
    labels = inputs.split(',')
    panels = [(s, a) for s, a in zip(labels, args) if isinstance(a, Panels)]
    common = [c for c in panels[0][0][:2] if all(c in s[:2] for s, _ in panels)]
    label = common[0]
    reduced = expr.replace(label, '')
    take = [s.find(label) for s in labels]
    pos, n = out.find(label), panels[0][1].n
    for i in range(n):
        pieces = [a[_at(p, i)] if p >= 0 else a for p, a in zip(take, args)]
        result = np.einsum(reduced, *pieces, optimize=True)
        if pos < 0:
            if i == 0:
                value = result
            else:
                value += result
        else:
            if i == 0:
                shape = result.shape
                value = np.empty(shape[:pos]+(n,)+shape[pos:], dtype=result.dtype)
            value[_at(pos, i)] = result
    return value


def project(a, q):
    """Project a two-virtual block, materializing retained indices only."""
    if not isinstance(a, Panels):
        return q.T @ a @ q
    rank = q.shape[1]
    out = np.empty((a.n, a.n, rank, rank))
    for k in range(a.n):
        out[k] = q.T @ a[k] @ q
    return out
