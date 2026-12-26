"""Spin-free generalized Wick expansion for MR-EOM through quadratic order.

A spatial vertex is one or two lines (creator, annihilator), with a conserved
spin on each. A link maps a creator to an annihilator. An open path leaves
one line in the output and a closed path sums two spins. The two matchings
inside a four-leg link supply the two terms of the antisymmetrized cumulant.
See docs/M5_MR_EOM_SPATIAL.md for the signs, normalization and examples.
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from string import ascii_lowercase

# Bit sets for the single-particle spaces. An identity line intersects them.
CORE, ACTIVE, VIRTUAL = 1, 2, 4
OCC = CORE | ACTIVE
ALL = OCC | VIRTUAL
_LINES = {
    "T": ((VIRTUAL, OCC), (VIRTUAL, OCC)),
    "Td": ((OCC, VIRTUAL), (OCC, VIRTUAL)),
    "SXD": ((VIRTUAL, OCC), (ACTIVE, OCC)),
    "U": ((ACTIVE, CORE), (ACTIVE, CORE)),
}


def _orders(sizes, normal):
    """Position of each vertex in the operator string and its coefficient.

    Vertex 0 is H. The other vertices are generator components. Equal
    positions mean a joint normal product with no internal contraction.
    """
    if len(sizes) == 2:
        return (((0, 1), 1), ((1, 0), -1))
    if normal:
        # [H,{Y^2}]/2 - Y[H,Y].
        return (((0, 1, 1), 0.5), ((1, 0, 0), -0.5), ((1, 0, 2), -1), ((2, 0, 1), 1))
    # [[H,Y],Y]/2. Sum the two orders of a single and a double.
    terms = (((0, 1, 2), 0.5), ((1, 0, 2), -1), ((2, 0, 1), 0.5))
    if sizes[1] != sizes[2]:
        terms += tuple(((h, b, a), w) for (h, a, b), w in terms)
    return terms


def _strings(p):
    """Cut zero, one or two distinct cycles of a full permutation.

    Each cut deletes a single link. Conversely every partial matching has
    a unique completion that closes each of its open spin paths separately.
    """
    cycles = []
    seen = set()
    for start in range(len(p)):
        if start in seen:
            continue
        cycle = []
        i = start
        while i not in seen:
            seen.add(i)
            cycle.append(i)
            i = p[i]
        cycles.append(cycle)
    sign = (-1) ** (len(p) - len(cycles))
    for rank in range(min(2, len(cycles)) + 1):
        for cut in combinations(cycles, rank):
            for free in product(*cut):
                yield free, sign * 2 ** (len(cycles) - rank)


def _symmetries(sizes, normal):
    """Relabel equivalent lines and identical generator vertices."""
    start = 0
    options = []
    for j, size in enumerate(sizes):
        basis = tuple(range(start, start + size))
        exchange = size == 2 and (j == 0 or not normal)
        options.append((basis, basis[::-1]) if exchange else (basis,))
        start += size
    for blocks in product(*options):
        yield sum(blocks, ())
        if len(sizes) == 3 and sizes[1] == sizes[2]:
            yield blocks[0] + blocks[2] + blocks[1]


def _links(domains, group, p, remaining):
    """Group matched edges into one- and two-particle contractions.

    Keep the creators on the left of the annihilators. A reversed edge
    then carries d-I. A four-leg cumulant may revisit a vertex as long as
    it also visits a different normal-ordered group.
    """
    if not remaining:
        yield (), 1
        return
    i = remaining[0]
    j = p[i]
    overlap = domains[i][0] & domains[j][1]
    g, h = group[i], group[j]
    if g != h:
        # With the allowed moves an intersection without active orbitals
        # is either a closed line (d=I) or a virtual line (d=0).
        if overlap & ACTIVE:
            for rest, w in _links(domains, group, p, remaining[1:]):
                yield (("d", i),) + rest, w
                if g > h:
                    yield (("I", i),) + rest, -w
        elif (g < h and overlap == CORE) or (g > h and overlap == VIRTUAL):
            for rest, w in _links(domains, group, p, remaining[1:]):
                yield (("I", i),) + rest, w if g < h else -w
    if overlap & ACTIVE:
        for pos, k in enumerate(remaining[1:], 1):
            if not domains[k][0] & domains[p[k]][1] & ACTIVE:
                continue
            if g == h == group[k] == group[p[k]]:
                continue
            others = remaining[1:pos] + remaining[pos + 1 :]
            for rest, w in _links(domains, group, p, others):
                yield (("L", i, k),) + rest, w


def _key(p, links, symmetries):
    """Canonical contraction graph, independent of dummy names."""

    def relabel(s):
        return tuple(
            sorted(
                (kind, tuple(sorted((s[i], s[p[i]]) for i in sites)))
                for kind, *sites in links
            )
        )

    return min(map(relabel, symmetries))


def _sxd_difference(owner, p, links):
    """Selected links of -Y(left) H Y(right) in the SXD residual.

    Link endpoints 0, 1, 2 belong to H, Y(left), Y(right). A four-leg
    cumulant is a single link for this connectivity test.
    """
    generators = False
    for _, *sites in links:
        touched = {owner[j] for i in sites for j in (i, p[i])}
        if 0 in touched and 1 in touched:
            return False
        generators |= 1 in touched and 2 in touched
    return generators


def _diagrams(name, sizes, alternate):
    normal = name == "SXD"
    owner = tuple(j for j, count in enumerate(sizes) for _ in range(count))
    domains = ((ALL, ALL),) * sizes[0] + sum((_LINES[name][:m] for m in sizes[1:]), ())
    symmetries = tuple(_symmetries(sizes, normal))
    orders = [
        (tuple(order[j] for j in owner), weight, alternate and order == (1, 0, 2))
        for order, weight in _orders(sizes, normal)
    ]
    # The SXD vertex is oriented with the virtual line first. The other
    # orientation gives an identical term, canceling its factor of 1/2.
    halves = sizes[0] - 1 + (0 if normal else sum(m - 1 for m in sizes[1:]))
    indices = tuple(range(len(owner)))
    result = Counter()
    for p in permutations(indices):
        for free, spin in _strings(p):
            rest = tuple(i for i in indices if i not in free)
            if any(not (domains[i][0] & domains[p[i]][1]) for i in rest):
                continue
            terms = Counter()
            for group, weight, select in orders:
                for links, sign in _links(domains, group, p, rest):
                    if select and _sxd_difference(owner, p, links):
                        continue
                    terms[links] += sign * weight
            for links, v in terms.items():
                if v:
                    result[_key(p, links, symmetries)] += v * spin / 2**halves
    return ((links, v) for links, v in result.items() if v)


def _expression(sizes, links):
    """Indices for one tensor product. Put creators before annihilators."""
    n = sum(sizes)
    labels = list(range(2 * n))
    start = 0
    args = []
    for v, count in enumerate(sizes):
        rows = tuple(range(start, start + count))
        args.append(("H" if v == 0 else "Y", rows + tuple(i + n for i in rows)))
        start += count
    prev = {}
    for kind, pairs in links:
        prev.update({j: i for i, j in pairs})
        if kind == "I":
            ((i, j),) = pairs
            labels[n + j] = i
        else:
            args.append(
                (kind, tuple(i for i, j in pairs) + tuple(n + j for i, j in pairs))
            )
    free = tuple(i for i in range(n) if i not in prev.values())
    tail = []
    for i in free:
        j = i
        while j in prev:
            j = prev[j]
        tail.append(j + n)
    args.append(("out", free + tuple(tail)))
    return tuple((key, tuple(labels[j] for j in seq)) for key, seq in args)


def _restrict(name, sizes, links):
    """Propagate exact orbital supports. Return None for a structural zero."""
    args = _expression(sizes, links)
    limits = [ALL] * (2 * sum(sizes))
    for typ, inds in args[:-1]:
        if typ == "H":
            continue
        if typ == "d":
            shape = (OCC, OCC)
        elif typ == "L":
            shape = (ACTIVE,) * 4
        else:
            move = _LINES[name][: len(inds) // 2]
            shape = sum(zip(*move), ())
        for idx, space in zip(inds, shape):
            limits[idx] &= space
    densities = [seq for typ, seq in args if typ == "d"]
    holes = [seq[2:] for typ, seq in args if typ == "Y" and name == "SXD"]
    while True:
        before = limits.copy()
        for i, j in densities:
            limits[i] = limits[j] = limits[i] & limits[j]
        # At least one of the two SXD holes must be inactive.
        for i, j in holes:
            if limits[i] == ACTIVE:
                limits[j] &= CORE
            if limits[j] == ACTIVE:
                limits[i] &= CORE
        if 0 in limits:
            return None
        if before == limits:
            break
    labels = list(ascii_lowercase)
    for i, j in densities:
        if limits[i] == CORE:
            labels[j] = labels[i]
    return tuple(
        (typ, "".join(labels[i] for i in inds), tuple(limits[i] for i in inds))
        for typ, inds in args
        if typ != "d" or limits[inds[0]] != CORE
    )


@lru_cache(maxsize=5)
def expressions(name, alternate=False):
    """Coefficient, operands and result for every nonzero spatial diagram."""
    if alternate and name != "SXD":
        raise ValueError("The alternative link selection applies only to SXD")
    ranks = (1, 2) if name in ("T", "Td") else (2,)
    terms = Counter()
    for order in (1, 2):
        for sizes in product((1, 2), *([ranks] * order)):
            if order == 2 and sizes[1] > sizes[2]:
                continue
            for links, weight in _diagrams(name, sizes, alternate):
                graph = _restrict(name, sizes, links)
                if graph is not None:
                    terms[graph] += weight
    return tuple((v, key[:-1], key[-1][1:]) for key, v in terms.items() if v)
