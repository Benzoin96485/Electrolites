"""Ordered, unrelaxed SF 1-RDMs in an active spin-orbital basis.

Only matrices use the full spin-orbital dimension. Four-index amplitudes
stay in unrestricted blocks, with permutations represented by signed views.
See docs/M3_UEOM_SF_DENSITY.md for the algebra and index convention.
"""
import numpy as np


def _permutations(spin, tensor):
    """Complete missing mixed-spin permutations without duplicating like pairs."""
    i, j, a, b = spin
    yield spin, 1, tensor
    if i != j:
        yield (j, i, a, b), -1, tensor.swapaxes(0, 1)
    if a != b:
        yield (i, j, b, a), -1, tensor.swapaxes(2, 3)
    if i != j and a != b:
        yield (j, i, b, a), 1, tensor.transpose(1, 0, 3, 2)


class _Densities:
    """Common contractions for a ground state and any number of SF pairs."""

    def __init__(self, t1, t2, l1=None, l2=None, xp=np):
        self.xp = xp
        (na, va), (nb, vb) = (a.shape for a in t1)
        self.no = na + nb
        self.nv = va + vb
        self.occ = (slice(na), slice(na, self.no))
        self.vir = (slice(va), slice(va, self.nv))
        self.idx = (np.r_[0:na, self.no:self.no+va],
                    np.r_[na:self.no, self.no+va:self.no+self.nv])
        self.t = self._amplitudes(t1, t2)
        self.base = xp.zeros((self.no+self.nv,)*2)
        if l1 is None and l2 is None:
            # SF to SF only. No ground-state bra enters this matrix element.
            return
        self.lam = self._amplitudes(l1, l2)
        self.base[:self.no, :self.no] = xp.eye(self.no)
        self.base[self.no:, :self.no] = self.t[0].T
        self.traces = self._traces(self.t, self.lam)
        self.ground = self.base + self._linear(self.lam, self.traces)

    def _amplitudes(self, singles, doubles, delta=None):
        if delta is None:
            one = ((0, 0), (1, 1))
            two = ((0, 0, 0, 0), (0, 1, 0, 1), (1, 1, 1, 1))
        else:
            donor = int(delta == 1)
            one = ((donor, 1-donor),)
            singles = (singles[donor],)
            if delta == -1:
                two = ((0, 0, 1, 0), (0, 1, 1, 1))
                doubles = doubles[1:3]
            else:
                two = ((1, 0, 0, 0), (1, 1, 0, 1))
                doubles = (doubles[0], doubles[3])
        s = self.xp.zeros((self.no, self.nv))
        for (i, a), block in zip(one, singles):
            s[self.occ[i], self.vir[a]] = self.xp.asarray(block)
        d = tuple(view for label, block in zip(two, doubles)
                  for view in _permutations(label, self.xp.asarray(block)))
        return s, d

    def _traces(self, t, bra):
        """Occupied and virtual traces of the doubles, plus T1.T @ L1."""
        oo = self.xp.zeros((self.no, self.no))
        vv = t[0].T @ bra[0]
        for (i, m, a, b), u, x in bra[1]:
            for (j, n, c, d), v, y in t[1]:
                if (m, a, b) == (n, c, d):
                    oo[self.occ[i], self.occ[j]] += (
                        .5*u*v*self.xp.einsum('imef,jmef->ij', x, y))
                if (i, m, a) == (j, n, c):
                    vv[self.vir[d], self.vir[b]] += (
                        .5*u*v*self.xp.einsum('mnea,mneb->ab', y, x))
        return oo, vv

    def _contract(self, doubles, singles):
        out = self.xp.zeros_like(singles)
        for (i, j, a, b), sign, x in doubles:
            part = singles[self.occ[j], self.vir[b]]
            out[self.occ[i], self.vir[a]] += sign*self.xp.einsum('ijab,jb->ia', x, part)
        return out

    def _linear(self, bra, traces, direction=None):
        """Term linear in the bra, or its analytic derivative along direction."""
        amp = self.t if direction is None else direction
        oo, vv = traces if direction is None else self._traces(direction, bra)
        density = self.xp.zeros_like(self.base)
        o, v = slice(self.no), slice(self.no, None)
        density[o, o] = -bra[0] @ amp[0].T - oo
        density[v, v] = vv
        vo = self._contract(amp[1], bra[0]).T - self.t[0].T @ oo - vv @ self.t[0].T
        if direction is None:
            density[o, v] = bra[0]
        else:
            # Product rule for the additional explicit T1 in the vo block.
            vo -= direction[0].T @ traces[0] + traces[1] @ direction[0].T
        density[v, o] = vo
        return density

    def _ordered(self, bra, traces, right):
        # Move R through exp(-T) O exp(T). The commutator gives the
        # derivative. The remaining bra times R gives a scalar (handled
        # separately) and singles from L2 R1.
        z = (self._contract(bra[1], right[0]), ())
        return (self._linear(bra, traces, right)
                + self._linear(z, self._traces(self.t, z)))

    def pair(self, right, left, delta, unpack=lambda v: v):
        """Return full 0k, k0 and kk matrices for a normalized SF pair."""
        r = self._amplitudes(*unpack(right), delta)
        x = self._amplitudes(*unpack(left), delta)
        traces = self._traces(self.t, x)
        d0k = self._ordered(self.lam, self.traces, r)
        d0k[self.no:, :self.no] += r[0].T
        dk0 = self._linear(x, traces)
        dkk = self.base + self._ordered(x, traces, r)
        return d0k, dk0, dkk

    def between(self, left, rights, delta, unpack):
        """SF <i|q+ p|j> for disjoint roots of the same spin direction."""
        x = self._amplitudes(*unpack(left), delta)
        traces = self._traces(self.t, x)
        for row in rights:
            r = self._amplitudes(*unpack(row), delta)
            # The scalar <X_i|R_j> multiplying the base density is zero.
            yield self._ordered(x, traces, r)
            del r
