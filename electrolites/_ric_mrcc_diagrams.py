"""Spin-free generalized Wick terms of RIC-MRCCSD.

This extends the line and link notation of ``_mr_eom_diagrams`` by
three-body cumulants and by amplitude vertices of several types:

Y  all amplitudes,
E  amplitudes without active indices,
A  amplitudes with at least one active index,
B  doubles with three active indices,
R  all amplitudes except B.

Only the connected terms of the nested commutators that RIC-MRCCSD keeps
are generated. See docs/M5_RIC_MRCC.md for the selection rules.
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from string import ascii_letters

from ._mr_eom_diagrams import (ACTIVE, ALL, CORE, OCC, VIRTUAL, _expression,
                               _key, _strings)

PART = ACTIVE | VIRTUAL
_LINE = {'H': (ALL, ALL), 'E': (VIRTUAL, CORE)}
_RANKS = {'B': (2,)}

# Operator orders (position of each vertex) and weights: [H,X] and [[H,X],Y].
_SINGLE = (((0, 1), 1.), ((1, 0), -1.))
_DOUBLE = (((0, 1, 2), 1.), ((1, 0, 2), -1.), ((1, 2, 0), -1.), ((2, 1, 0), 1.))


def _links(domains, group, p, remaining, top):
    """Contractions of the edges i -> p[i] as densities and cumulants.

    As in ``_mr_eom_diagrams._links``, with cumulants of up to top
    particles. A reversed edge carries d-I.
    """
    if not remaining:
        yield (), 1
        return
    i, rest = remaining[0], remaining[1:]
    g, h = group[i], group[p[i]]
    overlap = domains[i][0] & domains[p[i]][1]
    if g != h:
        if overlap & ACTIVE:
            for links, w in _links(domains, group, p, rest, top):
                yield (('d', i),) + links, w
                if g > h:
                    yield (('I', i),) + links, -w
        elif (g < h and overlap == CORE) or (g > h and overlap == VIRTUAL):
            for links, w in _links(domains, group, p, rest, top):
                yield (('I', i),) + links, w if g < h else -w
    for size in range(2, top + 1):
        for others in combinations(rest, size - 1):
            sites = (i,) + others
            if len({group[j] for k in sites for j in (k, p[k])}) == 1:
                continue
            if any(not domains[k][0] & domains[p[k]][1] & ACTIVE for k in sites):
                continue
            left = tuple(j for j in rest if j not in others)
            for links, w in _links(domains, group, p, left, top):
                yield (('L',) + sites,) + links, w


def _representatives(sizes):
    """Permutations up to the exchange of lines within a vertex, with multiplicities."""
    moves = tuple(_symmetries('HXY', sizes))
    for p in permutations(range(sum(sizes))):
        # s^-1 p s for involutions s
        orbit = {tuple(s[p[i]] for i in s) for s in moves}
        if p == min(orbit):
            yield p, len(orbit)


def _symmetries(types, sizes):
    """Exchange of the two lines of a vertex and of two equal vertices."""
    start, options = 0, []
    for size in sizes:
        block = tuple(range(start, start + size))
        options.append((block, block[::-1]) if size == 2 else (block,))
        start += size
    for blocks in product(*options):
        yield sum(blocks, ())
        if len(sizes) == 3 and types[1:2] == types[2:] and sizes[1] == sizes[2]:
            yield blocks[0] + blocks[2] + blocks[1]


def _diagrams(types, sizes, orders, top, scalar):
    owner = tuple(j for j, count in enumerate(sizes) for _ in range(count))
    domains = tuple(_LINE.get(types[j], (PART, OCC)) for j in owner)
    symmetries = tuple(_symmetries(types, sizes))
    groups = [(tuple(order[j] for j in owner), w) for order, w in orders]
    halves = sum(m - 1 for m in sizes)
    indices = tuple(range(len(owner)))
    result = Counter()
    for p, count in _representatives(sizes):
        for free, spin in _strings(p):
            if scalar and free:
                continue
            rest = tuple(i for i in indices if i not in free)
            if any(not domains[i][0] & domains[p[i]][1] for i in rest):
                continue
            terms = Counter()
            for group, weight in groups:
                for links, sign in _links(domains, group, p, rest, top):
                    terms[links] += sign * weight
            for links, v in terms.items():
                if v:
                    result[_key(p, links, symmetries)] += v * spin * count / 2**halves
    return ((links, v) for links, v in result.items() if v)


def _restrict(types, sizes, links):
    """Name the operands and intersect the orbital spaces of every index."""
    args = list(_expression(sizes, links))
    for j, typ in enumerate(types):
        args[j] = (typ, args[j][1])
    limits = [ALL] * (2 * sum(sizes))
    for typ, inds in args:
        rank = len(inds) // 2
        if typ in ('d', 'L'):
            shape = (OCC if typ == 'd' else ACTIVE,) * (2 * rank)
        elif typ == 'out':
            shape = (PART,) * rank + (OCC,) * rank
        else:
            c, a = _LINE.get(typ, (PART, OCC))
            shape = (c,) * rank + (a,) * rank
        for idx, space in zip(inds, shape):
            limits[idx] &= space
    densities = [seq for typ, seq in args if typ == 'd']
    for _ in range(len(densities) + 1):
        for i, j in densities:
            limits[i] = limits[j] = limits[i] & limits[j]
    if not all(limits[i] for _, inds in args for i in inds):
        return None
    labels = list(ascii_letters)
    for i, j in densities:
        if limits[i] == CORE:
            labels[j] = labels[i]
    return tuple((typ, ''.join(labels[i] for i in inds), tuple(limits[i] for i in inds))
                 for typ, inds in args if typ != 'd' or limits[inds[0]] != CORE)


def _expand(types, orders, top, scalar=False, factor=1.):
    terms = Counter()
    for sizes in product((1, 2), *(_RANKS.get(t, (1, 2)) for t in types[1:])):
        for links, weight in _diagrams(types, sizes, orders, top, scalar):
            graph = _restrict(types, sizes, links)
            if graph is not None:
                terms[graph] += factor * weight
    return terms


@lru_cache(maxsize=None)
def expressions(part):
    """(weight, operands, output) of the 'linear' or 'quadratic' commutator.

    The linear one is complete. In the quadratic one the residual has no
    cumulant and at most one amplitude with active indices. Its energy
    has no four-body cumulant and no product of two B.
    """
    if part == 'linear':
        terms = _expand('HY', _SINGLE, 3)
    elif part == 'quadratic':
        # E commutes with E and A, hence [[H,E],A] stands for both orders.
        terms = _expand('HEE', _DOUBLE, 1, factor=.5)
        terms.update(_expand('HEA', _DOUBLE, 1))
        terms = Counter({k: v for k, v in terms.items() if k[-1][1]})
        terms.update(_expand('HRR', _DOUBLE, 3, scalar=True, factor=.5))
        # The two orders differ: R and B can contract over active orbitals.
        terms.update(_expand('HRB', _DOUBLE, 3, scalar=True, factor=.5))
        terms.update(_expand('HBR', _DOUBLE, 3, scalar=True, factor=.5))
    else:
        raise ValueError("part must be 'linear' or 'quadratic'")
    return tuple((v, k[:-1], k[-1][1:]) for k, v in terms.items() if abs(v) > 1e-13)
