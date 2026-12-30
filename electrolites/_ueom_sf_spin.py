"""Projected e^-T S^2 e^T for collinear SF-CCSD and its UCCSD parent.

See docs/M3_UEOM_SF_SPIN.md. Work with a donor and an acceptor spin, in
that order. Only singles and one-body matrices span both spins. The
doubles products below never generate explicit triples or quadruples.
"""
from itertools import combinations
from typing import NamedTuple

import numpy as np

from ._ueom_sf_density import _permutations


_GROUND = ((0, 0, 0, 0), (0, 1, 0, 1), (1, 1, 1, 1))
_FLIP = ((0, 0, 1, 0), (0, 1, 1, 1))
_DOUBLE = ((0, 0, 1, 1),)


def _views(doubles):
    """All required permutations as signed views, including mixed pairs."""
    return {label: (sign, view) for key, value in doubles.items()
            for label, sign, view in _permutations(key, value)}


class _One(NamedTuple):
    h: object  # (incoming electron, outgoing electron) within occupied
    v: object  # same order within virtual
    x: object  # (hole, particle) for excitation
    q: object  # (hole, particle) for de-excitation


def _shuffles():
    # Antisymmetrize a product of doubles independently in the holes
    # and particles. The first two indices in either list go to T2.
    for i, j in combinations(range(4), 2):
        yield (i, j) + tuple(k for k in range(4) if k not in (i, j)), (-1)**(i+j-1)


_SHUFFLES = tuple(_shuffles())


def _reduce_pair(e, q, pair, first, second):
    """Remove one contracted hole-particle pair from a product of tensors.

    When the indices are on different factors, convert only the virtual
    index to an occupied one. The final binary contraction sums this index.
    """
    i, a = pair
    # The two factors enter symmetrically in the final einsum.
    if a in second[0]:
        first, second = second, first
    axes, tensor = first
    out = axes.replace(a, '').replace(i, '') if i in axes else axes.replace(a, i)
    return (out, e(f'{axes},{pair}->{out}', tensor, q)), second


class _SpinSquare:
    """A fixed ordered pair of spin ladders on the active orbitals."""

    def __init__(self, t1, t2, cross, donor_core, acceptor_core, core_core,
                 nelec, xp=np):
        self.xp, self.e = xp, xp.einsum
        (i, a), (j, b) = (t.shape for t in t1)
        no, nv = i+j, a+b
        self.sizes = ((i, j), (i, j), (a, b), (a, b))
        self.o = (slice(0, i), slice(i, no))
        self.v = (slice(0, a), slice(a, nv))
        self.t = _views(dict(zip(_GROUND, map(xp.asarray, t2))))
        self.nelec = nelec
        self.core = (core_core**2).sum()

        # Active one-body operators in occupied-donor, occupied-acceptor,
        # virtual-donor, virtual-acceptor order. Conjugate exactly by T1.
        d = xp.asarray(np.r_[0:i, no:no+a])
        f = xp.asarray(np.r_[i:no, no+a:no+nv])
        plus = xp.eye(no+nv)
        for o, v, t in zip(self.o, self.v, t1):
            plus[no:, :no][v, o] = xp.asarray(t).T
        minus = 2*xp.eye(no+nv) - plus

        def transform(op):
            m = minus @ op @ plus
            return _One(m[:no, :no].T, m[no:, no:].T, m[no:, :no].T, m[:no, no:])

        # B flips another donor electron, A reverses it. W subtracts
        # B's one-body contraction and all exchange with a frozen core.
        lift = xp.zeros_like(minus)
        lift[f[:, None], d] = xp.asarray(cross.T)
        self.b, self.a = transform(lift), transform(lift.T)
        w = xp.zeros_like(minus)
        w[d[:, None], d] = -xp.asarray(cross @ cross.T + acceptor_core @ acceptor_core.T)
        w[f[:, None], f] = -xp.asarray(donor_core.T @ donor_core)
        self.w = transform(w)
        self.k1 = self.b.x + self._reduce(self.b.q, self.t)
        dt = self._zeros(_FLIP)
        self._rotate(dt, self.b.h, self.b.v, self.t)
        self.dt = _views(dt)

    def _scalar(self, flip):
        nd, nf = self.nelec
        ms = (nd-nf)*.5 - flip
        return ms*ms + (nd+nf)*.5 - self.core + self.w.h.trace()

    def _zeros(self, keys):
        return {k: self.xp.zeros(tuple(s[i] for s, i in zip(self.sizes, k))) for k in keys}

    def _reduce(self, q, d):
        """Q d, de-excite a doubles tensor to singles."""
        out = self.xp.zeros_like(q)
        for (i, j, a, b), (sign, x) in d.items():
            out[self.o[i], self.v[a]] += sign*self.e(
                'ijab,jb->ia', x, q[self.o[j], self.v[b]])
        return out

    def _rotate(self, out, h, v, d):
        """Apply the rank-preserving part D to all four lines."""
        e, occ, vir = self.e, self.o, self.v
        for (i, j, a, b), y in out.items():
            for m in (0, 1):
                if (i, m, a, b) in d:
                    s, x = d[i, m, a, b]
                    y -= s*e('jm,imab->ijab', h[occ[j], occ[m]], x)
                if (m, j, a, b) in d:
                    s, x = d[m, j, a, b]
                    y -= s*e('im,mjab->ijab', h[occ[i], occ[m]], x)
                if (i, j, a, m) in d:
                    s, x = d[i, j, a, m]
                    y += s*e('cb,ijac->ijab', v[vir[m], vir[b]], x)
                if (i, j, m, b) in d:
                    s, x = d[i, j, m, b]
                    y += s*e('ca,ijcb->ijab', v[vir[m], vir[a]], x)

    def _wedge(self, out, x, s):
        """Product of two singles, antisymmetric in both index pairs."""
        e, o, v = self.e, self.o, self.v
        for (i, j, a, b), y in out.items():
            y += e('ia,jb->ijab', x[o[i], v[a]], s[o[j], v[b]])
            y -= e('ib,ja->ijab', x[o[i], v[b]], s[o[j], v[a]])
            y -= e('ja,ib->ijab', x[o[j], v[a]], s[o[i], v[b]])
            y += e('jb,ia->ijab', x[o[j], v[b]], s[o[i], v[a]])

    def _triple(self, out, q, x, d):
        """Q(x wedge d). The last term contracts one index on each factor."""
        scalar = (q*x).sum()
        for k, y in out.items():
            if k in d:
                sign, a = d[k]
                y += sign*scalar*a
        self._wedge(out, x, self._reduce(q, d))
        self._rotate(out, x @ q.T, -q.T @ x, d)

    def _quadruple(self, out, r, *, ground=False):
        """Q_A Q_B(T2 wedge R2), or half this term with R2 = T2."""
        q = self.a.q[self.o[0], self.v[1]]
        g = self.b.q[self.o[1], self.v[0]]
        for (i, j, a, b), y in out.items():
            # Output ijab. The pair kC belongs to A, Md to B.
            spins = (i, j, 0, 1, a, b, 1, 0)
            for holes, sh in _SHUFFLES:
                if ground and holes[0] != 0:
                    # Equal factors. Keep just one of each complementary pair.
                    continue
                for particles, sp in _SHUFFLES:
                    left = holes[:2] + tuple(n+4 for n in particles[:2])
                    right = holes[2:] + tuple(n+4 for n in particles[2:])
                    tl = tuple(spins[n] for n in left)
                    tr = tuple(spins[n] for n in right)
                    if tl not in self.t or tr not in r:
                        continue
                    st, x = self.t[tl]
                    sr, z = r[tr]
                    axes = 'ijkMabCd'
                    u = ''.join(axes[n] for n in left), x
                    w = ''.join(axes[n] for n in right), z
                    u, w = _reduce_pair(self.e, q, 'kC', u, w)
                    u, w = _reduce_pair(self.e, g, 'Md', u, w)
                    y += (sh*sp*st*sr)*self.e(f'{u[0]},{w[0]}->ijab', u[1], w[1])

    def target(self, single, holes, particles):
        """Apply the target operator in donor-to-acceptor SF layout."""
        a, b, w = self.a, self.b, self.w
        s = self.xp.zeros_like(b.x)
        s[self.o[0], self.v[1]] = single
        r = _views(dict(zip(_FLIP, (holes, particles))))
        # After another same-direction spin flip only doubles and triples
        # can feed the final singles and doubles projections.
        k = self._zeros(_DOUBLE)
        self._wedge(k, self.k1, s)
        self._rotate(k, b.h, b.v, r)
        k = _views(k)
        c = self._scalar(1)
        one = self._reduce(a.q, k) + c*s + s @ w.v - w.h @ s + self._reduce(w.q, r)
        two = self._zeros(_FLIP)
        self._rotate(two, a.h, a.v, k)
        self._triple(two, a.q, b.x, r)
        self._triple(two, a.q, s, self.dt)
        self._quadruple(two, r)
        self._wedge(two, w.x, s)
        self._rotate(two, w.h, w.v, r)
        self._triple(two, w.q, s, self.t)
        for label, y in two.items():
            y += c*r[label][1]
        return one[self.o[0], self.v[1]], *two.values()

    def parent(self, l1, l2):
        """Contract the CCSD parent with its independent Lambda bra."""
        a, b, w, x = self.a, self.b, self.w, self.k1
        scalar = (a.q*x).sum()
        one = x @ a.v - a.h @ x + self._reduce(a.q, self.dt)
        one += w.x + self._reduce(w.q, self.t)
        two = self._zeros(_GROUND)
        self._wedge(two, a.x, x)
        self._rotate(two, a.h, a.v, self.dt)
        self._triple(two, a.q, b.x, self.t)
        self._quadruple(two, self.t, ground=True)
        self._rotate(two, w.h, w.v, self.t)
        result = self._scalar(0) + scalar
        for o, v, bra in zip(self.o, self.v, l1):
            result += (self.xp.asarray(bra)*one[o, v]).sum()
        for (key, y), bra, factor in zip(two.items(), l2, (.25, 1., .25)):
            # The final e^-T2 subtracts the reference projection times T2.
            y -= scalar*self.t[key][1]
            result += factor*(self.xp.asarray(bra)*y).sum()
        return float(result)
