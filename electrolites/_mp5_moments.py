"""Algebra of the MP5 energy and its Fock and ERI derivatives."""

from dataclasses import dataclass

from ._mp5_tensor import evaluate
from ._mp5_terms import FIRST, SECOND, QUADRUPLES, FIFTH, RANK, metric, terms


@dataclass
class Moments:
    parts: dict[str, float]
    blocks: dict[str, object]
    oo: list
    vv: list


def _spins(rank, nb):
    return (0,) * (rank - nb) + (1,) * nb


def _antisymmetrize(x, r, nb, restricted):
    """Orthogonal projector onto the independent same-spin coordinates."""
    for k in (0, r):
        for a, n in ((k, r - nb), (k + r - nb, nb)):
            if n >= 2:
                x = (x - x.swapaxes(a, a + 1)) * 0.5
            if n == 3:
                x = (x - x.swapaxes(a, a + 2) - x.swapaxes(a + 1, a + 2)) / 3
    if restricted and nb * 2 == r:
        # The alpha-beta block is invariant to simultaneous spin exchange.
        x = (x + x.transpose(1, 0, 3, 2)) * 0.5
    return x


def _inverse(block, x, eo, ev, restricted):
    """Solve D y = P x/w for an amplitude or its adjoint."""
    r, nb = RANK[block[0]], int(block[1])
    spins = _spins(r, nb)
    x = _antisymmetrize(x, r, nb, restricted)
    occupied = virtual = 0.0
    for i, s in enumerate(spins):
        shape = (-1,) + (1,) * (r - i - 1)
        occupied = occupied + eo[s].reshape(shape)
        virtual = virtual + ev[s].reshape(shape)
    gap = occupied.reshape(occupied.shape + (1,) * r) - virtual
    gap *= metric(r, nb, restricted)
    return x / gap


def _fock(xp, key, restricted, oo, vv, left, right):
    """Add -<left|dD|right>, including off-diagonal Fock elements."""
    r, nb = RANK[key[0]], int(key[1])
    # Exchanging like-spin labels on both sides cancels the signs.
    for i, s, copies in ((0, 0, r - nb), (r - nb, 1, nb)):
        if not copies:
            continue
        w = copies * metric(r, nb, restricted)
        if restricted:
            s = 0
        for bars, k, weight in ((oo, i, -w), (vv, r + i, w)):
            axes = tuple(j for j in range(2 * r) if j != k)
            bars[s] += weight * xp.tensordot(left, right, (axes, axes))


class Space:
    """Canonical spin blocks and the nonvanishing linked contractions."""

    def __init__(self, nocc, nvir, restricted):
        self.nocc, self.nvir = nocc, nvir
        self.restricted = restricted
        self.shapes = {}
        for name in "tsdu":
            r = RANK[name]
            for nb in range((r // 2 if restricted else r) + 1):
                if r - nb <= min(nocc[0], nvir[0]) and nb <= min(nocc[1], nvir[1]):
                    spins = _spins(r, nb)
                    self.shapes[name + str(nb)] = tuple(a[s] for a in (nocc, nvir) for s in spins)
        self.terms = {}
        self.eri_shapes = {}
        for pair in FIRST + SECOND + QUADRUPLES + FIFTH:
            rows = self.terms[pair] = tuple(
                t for t in terms(pair, restricted) if all(k in self.shapes for k in t.blocks[1:])
            )
            for t in rows:
                key = t.blocks[0]
                self.eri_shapes[key] = tuple(
                    (nocc if i.lower() == "o" else nvir)[int(i.isupper())] for i in key
                )

    def compute(self, xp, eps, integrals, density, tiles=None):
        """Return MP2 through MP5 increments and optional integral derivatives."""
        eo = [e[:n] for n, e in zip(self.nocc, eps)]
        ev = [e[n:] for n, e in zip(self.nocc, eps)]

        def solve(k, x):
            return _inverse(k, x, eo, ev, self.restricted)

        arrays = dict(integrals)
        num = {k: xp.zeros(shape) for k, shape in self.shapes.items()}

        def apply(pair, bars=None, wrt="", energy=True):
            return evaluate(xp, self.terms[pair], arrays, bars, wrt, energy, tiles)

        # <0|W|t> gives the source of first-order doubles.
        apply("t0", num, "t", False)
        parts = dict(e2=0.0, e3=0.0, e4_s=0.0, e4_d=0.0, e4_t=0.0)
        for k in [x for x in num if x[0] == "t"]:
            b = num.pop(k)
            arrays[k] = solve(k, b)
            parts["e2"] += float(xp.vdot(arrays[k], b))

        # A(X,t) = <X|W|t>, X = second-order S, D and T. The same
        # sources give E3 = <t|W|t> and the S, D, T terms of E4.
        for pair in SECOND:
            apply(pair, num, "sdu", False)
        for k in tuple(num):
            b = num.pop(k)
            arrays[k] = solve(k, b)
            if k[0] == "d":
                parts["e3"] += float(xp.vdot(arrays["t" + k[1]], b))
            label = "t" if k[0] == "u" else k[0]
            parts["e4_" + label] += float(xp.vdot(arrays[k], b))

        # Explicit linked terms in t and X. u stands for triples.
        bars = {k: xp.zeros_like(v) for k, v in arrays.items()} if density else {}
        parts["e4_q"] = apply("qt", bars, "gt" if density else "")
        for pair in FIFTH:
            parts["e5_" + pair.replace("u", "t")] = apply(pair, bars, "gtsdu" if density else "")
        if not density:
            return Moments(parts, {}, [], [])

        oo = [xp.zeros((n, n)) for n in self.nocc]
        vv = [xp.zeros((n, n)) for n in self.nvir]
        # X-adjoint. E4 contributes X itself, E5 contributes its
        # projected derivative divided by D. Reuse the X storage to
        # form the left arguments for dA(X+lambda_X,t).
        for k in self.shapes:
            if k[0] == "t":
                continue
            x = arrays[k]
            left = solve(k, bars.pop(k))
            left += x
            _fock(xp, k, self.restricted, oo, vv, left, x)
            left += x
            if k[0] == "d":
                # One side of E3. Save the other side for lambda_t.
                left += arrays["t" + k[1]]
                bars[k] = x
            arrays[k] = left
        for pair in SECOND:
            apply(pair, bars, "gt", False)
        for k in self.shapes:
            if k[0] != "t":
                continue
            t = arrays[k]
            left = solve(k, bars.pop(k))
            left += t  # E2
            left += bars.pop("d" + k[1])  # other side of E3
            _fock(xp, k, self.restricted, oo, vv, left, t)
            arrays[k] = left + t
        apply("t0", bars, "g", False)
        for group in (oo, vv):
            if self.restricted:
                group[0] *= 0.5
                group[1] = group[0]
            for i, x in enumerate(group):
                group[i] = (x + x.T) * 0.5
        return Moments(parts, bars, oo, vv)
