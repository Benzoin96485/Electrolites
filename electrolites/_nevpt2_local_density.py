"""Unrelaxed densities in overlapping local particle spaces.

Each block has an ordered tuple of inactive holes, *local* particle
indices and an orthonormal active basis. The latter is shared across all
domains in a spin sector. Removing a spin orbital from both sides of the
density leaves matching holes and at most two spectator particles. Only
those particles need rectangular overlaps between different domains.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from math import comb, isqrt, prod

import numpy as np

from . import nevpt2_density as host


@dataclass(frozen=True)
class _Term:
    name: str
    ops: tuple
    sign: int
    flip_h: bool
    flip_p: bool


def _patterns(n, ne):
    # Active indices already run in operator order in all nine raw arrays.
    terms = defaultdict(list)
    for name, (left, right, _) in host.CLASSES.items():
        for s in (0, 1):
            for t in (0, 1):
                sign, holes, parts, act = host._canonical(
                    [
                        (left[0], True, s),
                        (left[1], False, s),
                        (right[0], True, t),
                        (right[1], False, t),
                    ]
                )
                ops = tuple((create, spin) for _, create, spin in act)
                counts = list(ne)
                for create, spin in reversed(ops):
                    counts[spin] += 1 if create else -1
                    if not 0 <= counts[spin] <= n:
                        break
                else:
                    h = tuple(spin for _, _, spin in holes)
                    p = tuple(spin for _, _, spin in parts)
                    flip_h = len(h) == 2 and holes[0][0] == "j"
                    flip_p = len(p) == 2 and parts[0][0] == "b"
                    terms[h, p].append(_Term(name, ops, sign, flip_h, flip_p))
    return terms


@dataclass
class _Part:
    # Shape (active rank, r, ..., r), with zero to two particle axes.
    t: np.ndarray
    u: np.ndarray | None


@dataclass
class _Sector:
    h: tuple
    p: tuple
    ne: tuple
    basis: np.ndarray
    # Each hole tuple can have several distinct domains (e.g., G roots).
    blocks: dict = field(default_factory=dict)

    def add(self, key, u, t):
        group = self.blocks.setdefault(key, {})
        label = id(u)
        if label in group:
            group[label].t += t
        else:
            group[label] = _Part(t.copy(order="C"), u)

    def items(self):
        for key, group in self.blocks.items():
            for x in group.values():
                yield key, x

    def at(self, key):
        return self.blocks.get(key, {}).values()

    @property
    def rank(self):
        return len(self.basis)


def _project(y, x):
    """Ket-domain representation of all shared particle indices of y."""
    if y.t.ndim == 1 or y.u is x.u:
        return y.t
    s = y.u.T @ x.u
    if y.t.ndim == 2:
        return y.t @ s
    return s.T @ y.t @ s


def _gram(x, y):
    """Zero to two spectator particles, both active axes free."""
    return x.t.reshape(len(x.t), -1) @ _project(y, x).reshape(len(y.t), -1).T


def _overlap(x, y):
    """Scalar overlap when the active bases also match."""
    return float(np.vdot(x.t, _project(y, x)))


def _remove_particle(x, y, k):
    """Remove particle k from x, contracting the remaining indices with y."""
    v = np.moveaxis(x.t, 1 + k, 1)
    f = _project(y, x).reshape(len(y.t), -1)
    return v.reshape(*v.shape[:2], -1) @ f.T


def _active(y, x, n, s, create):
    # Use the adjoint on the bra if that reduces ladder workspace. At
    # first order the reference is the only bra and has rank one.
    if y.rank * x.basis[0].size <= x.rank * y.basis[0].size:
        v, ne = host._ladder(y.basis, n, y.ne, s, not create)
        if v is None or ne != x.ne:
            raise ArithmeticError("incompatible active sectors in local density")
        return (v.reshape(n, y.rank, -1) @ x.basis.reshape(x.rank, -1).T).swapaxes(1, 2)
    v, ne = host._ladder(x.basis, n, x.ne, s, create)
    if v is None or ne != y.ne:
        raise ArithmeticError("incompatible active sectors in local density")
    return v.reshape(n, x.rank, -1) @ y.basis.reshape(y.rank, -1).T


class _Particles:
    """Batch small virtual updates into a bounded pair of host matrices."""

    def __init__(self, target):
        self.target = target
        self.left = np.empty((len(target), min(256, len(target))))
        self.right = np.empty_like(self.left)
        self.pos = 0

    def add(self, x, y, k, factor):
        # Remove the same particle from bra and ket. Project only the
        # spectator, so the two exposed orbitals can use their own domains.
        a = np.moveaxis(x.t, 1 + k, 0)
        b = np.moveaxis(y.t, 1 + k, 0)
        if a.ndim == 3 and x.u is not y.u:
            b = b @ (y.u.T @ x.u)
        g = a.reshape(len(a), -1) @ b.reshape(len(b), -1).T
        start = 0
        while start < len(b):
            step = min(len(b) - start, self.left.shape[1] - self.pos)
            sl = slice(start, start + step)
            buf = slice(self.pos, self.pos + step)
            self.left[:, buf] = x.u @ (factor * g[:, sl])
            self.right[:, buf] = y.u[:, sl]
            start += step
            self.pos += step
            if self.pos == self.left.shape[1]:
                self.flush()

    def flush(self):
        if self.pos:
            self.target += self.left[:, : self.pos] @ self.right[:, : self.pos].T
            self.pos = 0


class LocalSectors:
    """State-local contractions with a preflight at the retained ranks."""

    def __init__(self, ci, n, ne, nc, nv, nmo, budget, *, first=False):
        self.ci, self.n, self.ne = ci, n, ne
        self.nc, self.nv, self.nmo = nc, nv, nmo
        self.budget = budget
        self.first = first
        self.terms = _patterns(n, ne)
        self.maps = defaultdict(list)
        self.sectors = {}
        self._check(8 * self._base())

    def _base(self):
        n = self.n
        inverse = 2 * n**6 + 6 * n**4 + 8 * n**2 + 4
        # Includes embedding, final rotations and the virtual batch.
        return inverse + 12 * self.nmo**2 + 2 * self.nv * min(256, self.nv)

    def _check(self, estimate):
        if estimate > self.budget:
            raise MemoryError(
                f"local density requires about {estimate / 1e6:.2f} MB in "
                f"local storage, budget {self.budget / 1e6:.2f} MB. "
                "Reduce the active or retained domain ranks, use first order, "
                "or raise both workspace_mb and mc.max_memory."
            )

    def _electrons(self, h, p):
        return tuple(self.ne[s] + h.count(s) - p.count(s) for s in (0, 1))

    def _string_extent(self, ops):
        """Largest active tensor while successively applying the operators."""
        ne = list(self.ne)
        size = self.ci.size
        for i, (create, s) in enumerate(reversed(ops), 1):
            ne[s] += 1 if create else -1
            size = max(size, self.n**i * prod(comb(self.n, k) for k in ne))
        return size

    def _estimate(self, count, largest):
        n = self.n
        storage = self._base()
        # Include the reference ladder even if no excited sector survives.
        temporary = 6 * n * self.ci.size * n
        ranks = {((), ()): 1}
        for (h, p), terms in self.terms.items():
            ne = self._electrons(h, p)
            m = sum(n ** len(t.ops) for t in terms)
            unique = sum(n ** len(ops) for ops in {t.ops for t in terms})
            d = prod(comb(n, k) for k in ne)
            rank = min(unique, d)
            ranks[h, p] = rank
            storage += rank * (m + d)
            largest_ladder = max(
                prod(comb(n, k + (s == i) * op) for i, k in enumerate(ne))
                for s in (0, 1)
                for op in (-1, 1)
                if 0 <= ne[s] + op <= n
            )
            # Intermediate determinants can outnumber the final sector,
            # especially just below full active occupancy.
            strings = max(self._string_extent(t.ops) for t in terms)
            temporary = max(temporary, 8 * m * d, 4 * strings)
            if not self.first:
                temporary = max(temporary, 6 * n * rank * largest_ladder)
            else:
                # Only single active ladders ending in the reference.
                temporary = max(temporary, 6 * n * d)
            for t in terms:
                k = t.name[0]
                # Same-spin ordered holes can contribute a second block.
                copies = 2 if host._weight(h) < 1 else 1
                storage += copies * rank * count[k]
                local = largest[k]
                temporary = max(
                    temporary,
                    8 * max(m, rank) * local,
                    4 * rank * max(self.nv, 1) * max(1, n),
                )
        # In an active/virtual or core/virtual contraction, both active
        # ranks and the exposed particle can be live simultaneously.
        largest_overlap = 0
        for (h, p), terms in self.terms.items():
            if not p:
                continue
            degree = len(p)
            volume = largest[terms[0].name[0]]
            width = volume if degree == 1 else isqrt(volume)
            for s in (0, 1):
                for _, _, p1 in host._removals(p, s):
                    remaining = [h] + [h1 for _, _, h1 in host._removals(h, s)]
                    for h1 in remaining:
                        if self.first and (h1 or p1):
                            continue
                        largest_overlap = max(
                            largest_overlap,
                            width * ranks[h, p] * ranks.get((h1, p1), 0),
                        )
        temporary += 4 * n * max(ranks.values()) ** 2 + 2 * largest_overlap
        return 8 * (storage + temporary)

    def reserve(self, equations):
        count, largest = defaultdict(int), defaultdict(int)
        for k, group in equations.items():
            for eq in group:
                for block in eq.blocks.values():
                    # Packed E must scatter to both hole orientations.
                    volume = prod(block.rhs.shape[1:])
                    count[k] += (2 if k == "E" else 1) * volume
                    largest[k] = max(largest[k], volume)
        self.terms = {
            key: terms
            for key, terms in self.terms.items()
            if count[terms[0].name[0]] and (not self.first or terms[0].name[0] in "ACD")
        }
        self.estimate = self._estimate(count, largest)
        self._check(self.estimate)
        self._initialize()

    def _initialize(self):
        ref = _Sector((), (), tuple(self.ne), self.ci[None])
        ref.add((), None, np.ones(1))
        self.sectors[(), ()] = ref
        for (h, p), terms in self.terms.items():
            vectors = [host._strings(self.ci, self.n, self.ne, t.ops) for t in terms]
            v = np.concatenate(vectors)
            u, s, vt = np.linalg.svd(v.reshape(len(v), -1), full_matrices=False)
            keep = s > 1e-13 * max(s.max(initial=0.0), 1e-300)
            if not keep.any():
                continue
            basis = vt[keep].reshape((-1,) + v.shape[1:])
            sector = _Sector(h, p, self._electrons(h, p), basis)
            self.sectors[h, p] = sector
            coeff = u[:, keep] * s[keep]
            pos = 0
            for term, vec in zip(terms, vectors):
                transform = term.sign * coeff[pos : pos + len(vec)].T
                self.maps[term.name].append((term, sector, transform))
                pos += len(vec)

    def _add(self, name, key, u, raw):
        for term, sector, transform in self.maps[name]:
            if len(key) != len(sector.h):
                raise ArithmeticError("wrong inactive label in local density")
            holes = key[::-1] if term.flip_h else key
            anti = host._weight(sector.h) < 1
            if anti and holes[0] == holes[1]:
                continue
            shape = (u.shape[1],) * len(sector.p) if sector.p else ()
            t = (transform @ raw).reshape((sector.rank,) + shape)
            if term.flip_p:
                t = t.swapaxes(1, 2)
            if host._weight(sector.p) < 1:
                t = t - t.swapaxes(1, 2)
            sector.add(holes, u, t)
            if anti:
                sector.add(holes[::-1], u, -t)

    def collect(self, cls, key, u, z):
        # z uses the same operator orientation and packed normalization
        # as the dense scatter. It has one column per local particle tuple.
        if cls in "DEGH":
            left, right = np.split(z, 2, axis=0)
            if cls == "D":
                self._add("D1", key, u, left)
                self._add("D2", key, u, right)
                return
            if cls == "E":
                self._add("E", key, u, left)
                self._add("E", key[::-1], u, right)
                return
            # Reversing the two commuting H operators swaps particles.
            # G has two active-removal orientations on the particle axes.
            rank = u.shape[1]
            z = left + right.reshape(-1, rank, rank).swapaxes(1, 2).reshape(left.shape)
        self._add(cls, key, u, z)

    @property
    def amplitude_bytes(self):
        return sum(
            x.t.nbytes
            for key, sector in self.sectors.items()
            if key != ((), ())
            for _, x in sector.items()
        )

    def _same(self, sector, dm):
        """Diagonal blocks and the sector norm, including domain cross terms."""
        nc, n = self.nc, self.n
        act = slice(nc, nc + n)
        vir = slice(nc + n, None)
        h, p = sector.h, sector.p
        w = host._weight(h) * host._weight(p)
        gram = np.zeros((sector.rank, sector.rank))
        for key, x in sector.items():
            for y in sector.at(key):
                gram += w * _gram(x, y)
        norm = float(np.trace(gram))
        if self.first and (h or p):
            return norm
        for s in (0, 1):
            v, _ = host._ladder(sector.basis, n, sector.ne, s, False)
            if v is not None:
                v = v.reshape(n, sector.rank, -1)
                dv = gram @ v
                dm[s, act, act] += v.reshape(n, -1) @ dv.reshape(n, -1).T
            for k, _, _ in host._removals(h, s):
                # Fix the spectator hole, then contract only occupied
                # pairs that actually meet there. Include both diagonals
                # and off-diagonal terms between distinct G-root domains.
                grouped = defaultdict(list)
                for key, x in sector.items():
                    grouped[key[:k] + key[k + 1 :]].append((key[k], x))
                factor = host._weight(p)
                for row in grouped.values():
                    for a, (i, x) in enumerate(row):
                        for b in range(a + 1):
                            j, y = row[b]
                            value = factor * _overlap(x, y)
                            dm[s, i, j] -= value
                            if a != b:
                                dm[s, j, i] -= value
            for k, _, _ in host._removals(p, s):
                batch = _Particles(dm[s, vir, vir])
                for key, x in sector.items():
                    for y in sector.at(key):
                        batch.add(x, y, k, host._weight(h))
                batch.flush()
        return norm

    def _cross(self, sector, bras, dm):
        """Upper off-diagonal blocks, including H with D, E and G."""
        nc, n = self.nc, self.n
        act = slice(nc, nc + n)
        vir = slice(nc + n, None)
        h, p = sector.h, sector.p
        for s in (0, 1):
            for k, sp, p1 in host._removals(p, s):
                other = bras.get((h, p1))
                if other is not None:
                    f = sp * (-1) ** (len(p1) + len(h)) * host._weight(h)
                    m = _active(other, sector, n, s, True)
                    for key, x in sector.items():
                        for y in other.at(key):
                            g = _remove_particle(x, y, k)
                            z = np.einsum("amb,tab->tm", g, m)
                            dm[s, act, vir] += f * (z @ x.u.T)
                for q, sh, h1 in host._removals(h, s):
                    other = bras.get((h1, p1))
                    if other is None:
                        continue
                    f = sp * sh * (-1) ** (len(p1) + len(h1))
                    m = (
                        sector.basis.reshape(sector.rank, -1)
                        @ other.basis.reshape(other.rank, -1).T
                    )
                    for key, x in sector.items():
                        for y in other.at(key[:q] + key[q + 1 :]):
                            g = _remove_particle(x, y, k)
                            z = np.einsum("amb,ab->m", g, m)
                            dm[s, key[q], vir] += f * (x.u @ z)
            for q, sh, h1 in host._removals(h, s):
                other = bras.get((h1, p))
                if other is not None:
                    f = -sh * host._weight(p)
                    m = _active(other, sector, n, s, False)
                    for key, x in sector.items():
                        for y in other.at(key[:q] + key[q + 1 :]):
                            z = np.einsum("ab,tab->t", _gram(x, y), m)
                            dm[s, key[q], act] += f * z

    def contract(self):
        nc, n = self.nc, self.n
        total = nc + n + self.nv
        dm = np.zeros((2, total, total))
        norms = defaultdict(float)
        bras = {((), ()): self.sectors[(), ()]} if self.first else self.sectors
        for (h, p), sector in self.sectors.items():
            norms[len(h), len(p)] += self._same(sector, dm)
            self._cross(sector, bras, dm)
        dm[:, np.arange(nc), np.arange(nc)] += (
            norms[0, 0] if self.first else sum(norms.values())
        )
        for i, j in ((0, nc), (nc, nc + n)):
            dm[:, j:, i:j] = dm[:, i:j, j:].swapaxes(1, 2)
        del norms[0, 0]
        return dm, norms
