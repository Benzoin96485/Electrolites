"""Linked matrix elements of the normal-ordered fluctuation potential.

Each row is (factor, chemist's integral, amplitudes...). Amplitudes have
their hole indices first and are antisymmetric separately in the two
index groups. The letters i through n denote holes. The first-order
doubles t and second-order s, d, u (triples) are independent variables.

A quadruple amplitude q stands for (1/2) t^2 and is expanded in every
row. The table keeps the connected contractions after the subtraction
of normalization terms. See docs/M5_MP5.md and tests/test_mp5_terms.py.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial

# (rank of bra, rank of ket). Interchanging bra and ket gives the
# transpose. Both sides of a scalar use real orbitals throughout.
_TABLE = {
    (2, 0): [(1 / 2, "iajb", "ijab")],
    (1, 1): [
        (1, "iame", "ia", "me"),
        (-1, "imae", "ia", "me"),
    ],
    (2, 1): [
        (1, "delf", "ilef", "id"),
        (-1, "klmf", "kmaf", "la"),
    ],
    (2, 2): [
        (1, "iame", "ijab", "mjeb"),
        (-1, "imae", "ijab", "mjeb"),
        (1 / 4, "kmln", "klcd", "mncd"),
        (1 / 4, "cedf", "klcd", "klef"),
    ],
    (3, 1): [(1 / 2, "kelf", "iklaef", "ia")],
    (3, 2): [
        (1 / 2, "delf", "ijlaef", "ijad"),
        (-1 / 2, "klmf", "ikmabf", "ilab"),
    ],
    (3, 3): [
        (1 / 4, "iame", "ijkabc", "mjkebc"),
        (-1 / 4, "imae", "ijkabc", "mjkebc"),
        (1 / 12, "kmln", "iklacd", "imnacd"),
        (1 / 12, "cedf", "iklacd", "iklaef"),
    ],
    (4, 2): [
        (-1 / 2, "kelf", "ijae", "klbf", "ijab"),
        (1 / 8, "kelf", "ijef", "klab", "ijab"),
        (-1 / 2, "kelf", "ikab", "jlef", "ijab"),
        (1 / 2, "kelf", "ikae", "jlbf", "ijab"),
        (-1 / 2, "kelf", "ikaf", "jlbe", "ijab"),
    ],
    (4, 3): [
        (1 / 4, "delf", "ijab", "klef", "ijkabd"),
        (-1 / 2, "delf", "ijae", "klbf", "ijkabd"),
        (1 / 2, "delf", "ijaf", "klbe", "ijkabd"),
        (1 / 4, "delf", "ijef", "klab", "ijkabd"),
        (-1 / 4, "klmf", "ijab", "kmcf", "ijlabc"),
        (-1 / 4, "klmf", "ijaf", "kmbc", "ijlabc"),
        (1 / 2, "klmf", "ikab", "jmcf", "ijlabc"),
        (1 / 2, "klmf", "ikaf", "jmbc", "ijlabc"),
    ],
}

# Four-body diagonal. The occupied-virtual terms involve the direct
# and exchange parts of a particle-hole scattering matrix element.
_PH = [
    (-1 / 2, "ijab", "klcd", "mjec", "klbd"),
    (1 / 2, "ijab", "klcd", "mjcd", "kleb"),
    (-1, "ijab", "klcd", "mjbd", "klec"),
    (-1 / 2, "ijab", "klcd", "mkeb", "jlcd"),
    (1, "ijab", "klcd", "mkec", "jlbd"),
    (-1, "ijab", "klcd", "mkcd", "jleb"),
    (2, "ijab", "klcd", "mkbd", "jlec"),
    (1 / 4, "ijcd", "klab", "mjcd", "kleb"),
    (-1 / 2, "ijcd", "klab", "mjbd", "klec"),
    (-1 / 2, "ijcd", "klab", "mkcd", "jleb"),
    (1, "ijcd", "klab", "mkbd", "jlec"),
]
_TABLE[4, 4] = [
    (factor * c, g, *t) for factor, g in ((1, "iame"), (-1, "imae")) for c, *t in _PH
] + [
    (-1 / 4, "kmln", "ijab", "klcd", "ijac", "mnbd"),
    (1 / 16, "kmln", "ijab", "klcd", "ijcd", "mnab"),
    (-1 / 2, "kmln", "ijab", "klcd", "imab", "jncd"),
    (1, "kmln", "ijab", "klcd", "imac", "jnbd"),
    (1 / 8, "kmln", "ikab", "jlcd", "imab", "jncd"),
    (-1 / 2, "kmln", "ikab", "jlcd", "imac", "jnbd"),
    (1 / 8, "kmln", "ikab", "jlcd", "imcd", "jnab"),
    (-1 / 8, "kmln", "ikab", "jlcd", "inab", "jmcd"),
    (1 / 2, "kmln", "ikab", "jlcd", "inac", "jmbd"),
    (-1 / 8, "kmln", "ikab", "jlcd", "incd", "jmab"),
    (-1 / 2, "cedf", "ijab", "klcd", "ijae", "klbf"),
    (1 / 16, "cedf", "ijab", "klcd", "ijef", "klab"),
    (-1 / 4, "cedf", "ijab", "klcd", "ikab", "jlef"),
    (1, "cedf", "ijab", "klcd", "ikae", "jlbf"),
    (1 / 8, "cedf", "ijac", "klbd", "ijae", "klbf"),
    (-1 / 8, "cedf", "ijac", "klbd", "ijaf", "klbe"),
    (1 / 8, "cedf", "ijac", "klbd", "ijbf", "klae"),
    (-1 / 8, "cedf", "ijac", "klbd", "ijbe", "klaf"),
    (-1 / 2, "cedf", "ijac", "klbd", "ikae", "jlbf"),
    (1 / 2, "cedf", "ijac", "klbd", "ikaf", "jlbe"),
]

RANK = {"0": 0, "t": 2, "s": 1, "d": 2, "u": 3, "q": 4}
FIRST = ("t0",)
SECOND = ("ts", "dt", "ut")
QUADRUPLES = ("qt",)
FIFTH = ("ss", "ds", "us", "dd", "ud", "qd", "uu", "qu", "qq")


def metric(rank, nb, restricted):
    """Weight of a spin block in the determinant scalar product."""
    na = rank - nb
    copies = 2 if restricted and na != nb else 1
    return copies / (factorial(na) * factorial(nb)) ** 2


@dataclass(frozen=True)
class Term:
    factor: float
    blocks: tuple[str, ...]  # integral spin classes, then amplitude blocks
    indices: tuple[str, ...]


def _amplitude(indices, spin, restricted):
    r = len(indices) // 2
    holes, particles = indices[:r], indices[r:]
    nb = sum(map(spin.get, holes))
    if nb != sum(map(spin.get, particles)):
        return None
    # Global spin inversion maps an amplitude with majority beta to
    # the corresponding majority-alpha amplitude for an RHF reference.
    swap = restricted and 2 * nb > r
    key = spin.get
    sign = 1
    labels = ""
    for group in (holes, particles):
        n = sum(key(a) > key(b) for j, b in enumerate(group) for a in group[:j])
        sign *= (-1) ** n
        labels += "".join(sorted(group, key=key, reverse=swap))
    return (r - nb if swap else nb), labels, sign


def _integral(g, spin, restricted):
    """Canonicalize chemist's ERIs using their eightfold permutation symmetry."""
    pairs = []
    for a, b in (g[:2], g[2:]):
        x = "".join("o" if k >= "i" else "v" for k in (a, b))
        if x == "vo":
            x, a, b = "ov", b, a
        pairs.append((x.upper() if not restricted and spin[a] else x, a + b))
    pairs.sort()
    return tuple(map("".join, zip(*pairs)))


def _signature(term):
    """Identify spin contractions differing only by permutations.

    An endpoint is the integral slot 0..3 or an amplitude's set of
    indistinguishable legs (alpha or beta, occupied or virtual). Sorting
    the incident edges puts like-spin legs in canonical order. Two
    parallel edges are sorted by their dummy index at both ends, so
    their relative order cannot affect the total fermionic sign.
    """
    order = sorted(range(1, len(term.blocks)), key=term.blocks.__getitem__)
    slots = [tuple(range(4))]
    labels = [term.indices[0]]
    for j, i in enumerate(order, 1):
        name, beta = term.blocks[i]
        b = int(beta)
        a = RANK[name] - b
        k = 4 * j
        slots.append((k,) * a + (k + 1,) * b + (k + 2,) * a + (k + 3,) * b)
        labels.append(term.indices[i])
    edges = {}
    for row, keys in zip(slots, labels):
        for u, key in zip(row, keys):
            edges.setdefault(key, []).append(u)
    sign = 1
    for row, keys in zip(slots[1:], labels[1:]):
        legs = [(u, sum(edges[k]), k) for u, k in zip(row, keys)]
        sign *= (-1) ** sum(x > y for j, y in enumerate(legs) for x in legs[:j])
    blocks = (term.blocks[0], *(term.blocks[i] for i in order))
    return (blocks, tuple(sorted(map(tuple, edges.values())))), sign


def _combine(rows):
    weights = {}
    for term in rows:
        key, sign = _signature(term)
        first, phase, weight = weights.get(key, (term, sign, 0.0))
        weights[key] = first, phase, weight + sign * phase * term.factor
    return tuple(Term(c, row.blocks, row.indices) for row, _, c in weights.values() if c)


@lru_cache(None)
def terms(pair, restricted):
    """Block a linked scalar by spin. The spatial Coulomb integrals
    conserve spin separately on each of their two index pairs."""
    left, right = pair
    names = pair.replace("q", "tt").replace("0", "")
    out = []
    for factor, g, *amplitudes in _TABLE[RANK[left], RANK[right]]:
        labels = sorted(set("".join(amplitudes)) - set(g))
        mult = 2 if pair in FIFTH and left != right else 1
        for trial in product((0, 1), repeat=len(labels) + 2):
            s, u = trial[:2]
            if restricted and s:
                continue
            spin = dict(zip(labels, trial[2:]))
            spin.update(zip(g, (s, s, u, u)))
            weight = factor * mult * (2 if restricted else 1)
            blocks, indices = [], []
            for name, idx in zip(names, amplitudes):
                a = _amplitude(idx, spin, restricted)
                if a is None:
                    break
                nb, order, sign = a
                blocks.append(name + str(nb))
                indices.append(order)
                weight *= sign
            else:
                key, idx = _integral(g, spin, restricted)
                out.append(Term(weight, (key, *blocks), (idx, *indices)))
    return _combine(out)
