"""Spin-free operator algebra for internally contracted MRPT2: reduce
<0| E_{p1q1} ... E_{pnqn} |0> with core (c), active (a) and virtual (v)
indices to expectation values over the active space alone.

|0> = |core> (x) |c>: core orbitals doubly occupied, virtuals empty, c
the CAS vector.  An E_pq with an external index annihilates |0> from
one side:

* right killers (E|0> = 0 or 2 delta): q virtual, or p core
  (E_pq|0> = 2 delta_pq |0> if both are core, else 0);
* left killers (<0|E = 0): p virtual or q core (the rest).

Each external operator is commuted onto the side it kills with
[E_pq, E_rs] = d_qr E_ps - d_ps E_rq.  What is left is a product of
active E's, and of the opaque active operators

* ``F`` = sum_vw f_vw E_vw (the active block of the Fock operator) and
* ``H`` = sum h_vw E_vw + 1/2 sum (vw|xy)(E_vw E_xy - d_wx E_vy) (the
  active Hamiltonian, h = core-dressed one-electron integrals),

times Kronecker deltas and Fock/ERI factors with summed dummy indices.
``evaluate`` contracts the result with dense CI-space matrices (tests);
``contract_terms`` contracts it with given active strings and integrals
(numpy or cupy, density-fitted ERIs) and is what ``caspt2_gpu`` runs.

One-body transition operators may also have exactly one traceless
spin matrix T among E generators. Commutation leaves that matrix on
the surviving generator, and its closed-shell core trace vanishes.
For rank-two spin operators, two identical raising matrices R may
appear. Their mutual commutators vanish because R squared is zero.

Indices are tuples (name, space); names starting with '_' are summed
dummies.
"""
import itertools
from collections import defaultdict

import numpy as np

_counter = itertools.count()


def dummy(space):
    return ('_%d' % next(_counter), space)


def is_dummy(x):
    return x[0].startswith('_')


class Term:
    __slots__ = ('coef', 'deltas', 'factors', 'ops')

    def __init__(self, coef, deltas, factors, ops):
        self.coef = coef
        self.deltas = list(deltas)      # [(idx, idx)] between free indices
        self.factors = list(factors)    # [(name, (idx, ...))]
        self.ops = list(ops)            # [('E', p, q) | ('F',) | ('H',)]

    def copy(self):
        return Term(self.coef, self.deltas, self.factors, self.ops)

    def subst(self, old, new):
        def s(x):
            return new if x == old else x
        self.deltas = [(s(a), s(b)) for a, b in self.deltas]
        self.factors = [(n, tuple(s(x) for x in ix))
                        for n, ix in self.factors]
        self.ops = [(o[0],) + tuple(s(x) for x in o[1:]) for o in self.ops]

    def delta(self, a, b):
        """Multiply by delta(a, b); False if the term vanishes."""
        if a[1] != b[1]:
            return False
        if a == b:
            return True
        if is_dummy(b):
            self.subst(b, a)
        elif is_dummy(a):
            self.subst(a, b)
        else:
            self.deltas.append((a, b))
        return True

    def __repr__(self):
        d = ''.join('d(%s%s)' % (a[0], b[0]) for a, b in self.deltas)
        f = ''.join('%s[%s]' % (n, ','.join(x[0] for x in ix))
                    for n, ix in self.factors)
        o = ' '.join(op[0] if len(op) == 1 else
                     '%s%s%s' % (op[0], op[1][0], op[2][0])
                     for op in self.ops)
        return '%+.6g %s%s <%s>' % (self.coef, d, f, o)


def _right_killer(op):
    return op[0] in ('E', 'T', 'R') and (op[2][1] == 'v' or op[1][1] == 'c')


def _left_killer(op):
    return op[0] in ('E', 'T', 'R') and not _right_killer(op) and \
        (op[1][1] in 'cv' or op[2][1] in 'cv')


def _comm(a, b):
    """[a, b] for a = E_pq (any indices) and b = E_rs, F or H: a list of
    (coef, deltas, factors, ops) pieces replacing the pair."""
    p, q = a[1], a[2]
    if b[0] in ('E', 'T', 'R'):
        if a[0] == b[0] == 'R':
            return []
        if a[0] != 'E' and b[0] != 'E':
            raise NotImplementedError('only one spin tensor may enter a string')
        kind = b[0] if a[0] == 'E' else a[0]
        r, s = b[1], b[2]
        return [(1., [(q, r)], [], [(kind, p, s)]),
                (-1., [(p, s)], [], [(kind, r, q)])]
    if a[0] in ('T', 'R'):
        raise NotImplementedError('spin tensors support only E generators')
    out = []
    one = 'f' if b[0] == 'F' else 'h'
    if q[1] == 'a':
        w = dummy('a')
        out.append((1., [], [(one, (q, w))], [('E', p, w)]))
    if p[1] == 'a':
        v = dummy('a')
        out.append((-1., [], [(one, (v, p))], [('E', v, q)]))
    if b[0] == 'H':
        if q[1] == 'a':
            w, x, y = dummy('a'), dummy('a'), dummy('a')
            out.append((.5, [], [('g', (q, w, x, y))],
                        [('E', p, w), ('E', x, y)]))
            v, w, y = dummy('a'), dummy('a'), dummy('a')
            out.append((.5, [], [('g', (v, w, q, y))],
                        [('E', v, w), ('E', p, y)]))
            w, y = dummy('a'), dummy('a')
            out.append((-.5, [], [('g', (q, w, w, y))], [('E', p, y)]))
        if p[1] == 'a':
            v, x, y = dummy('a'), dummy('a'), dummy('a')
            out.append((-.5, [], [('g', (v, p, x, y))],
                        [('E', v, q), ('E', x, y)]))
            v, w, x = dummy('a'), dummy('a'), dummy('a')
            out.append((-.5, [], [('g', (v, w, x, p))],
                        [('E', v, w), ('E', x, q)]))
            v, w = dummy('a'), dummy('a')
            out.append((.5, [], [('g', (v, w, w, p))], [('E', v, q)]))
    return out


def reduce_terms(terms, h_eigen=True):
    """Fully reduce: no operator with an external index remains.  With
    ``h_eigen`` the CAS vector is an eigenvector of H (H|0> = eH |0>)."""
    done = []
    work = list(terms)
    while work:
        t = work.pop()
        ops = t.ops
        if h_eigen and ops and ops[-1] == ('H',):
            t = t.copy()
            t.ops = ops[:-1]
            t.factors.append(('eH', ()))
            work.append(t)
            continue
        if h_eigen and ops and ops[0] == ('H',):
            t = t.copy()
            t.ops = ops[1:]
            t.factors.append(('eH', ()))
            work.append(t)
            continue
        k = next((k for k in range(len(ops) - 1, -1, -1)
                  if _right_killer(ops[k])), None)
        if k is not None:
            op = ops[k]
            if k == len(ops) - 1:          # acts on |0>
                if op[0] in ('T', 'R') or op[2][1] != 'c':
                    continue
                t = t.copy()
                t.ops = ops[:-1]
                t.coef *= 2
                if t.delta(op[1], op[2]):
                    work.append(t)
                continue
            # E_k E_k+1 = E_k+1 E_k + [E_k, E_k+1]
            t1 = t.copy()
            t1.ops = ops[:k] + [ops[k + 1], op] + ops[k + 2:]
            work.append(t1)
            for c, dl, fac, new in _comm(op, ops[k + 1]):
                t2 = t.copy()
                t2.coef *= c
                t2.ops = ops[:k] + new + ops[k + 2:]
                t2.factors += fac
                if all(t2.delta(a, b) for a, b in dl):
                    work.append(t2)
            continue
        k = next((k for k in range(len(ops)) if _left_killer(ops[k])), None)
        if k is not None:
            op = ops[k]
            if k == 0:
                continue
            # E_k-1 E_k = E_k E_k-1 + [E_k-1, E_k] = E_k E_k-1 - [E_k, E_k-1]
            t1 = t.copy()
            t1.ops = ops[:k - 1] + [op, ops[k - 1]] + ops[k + 1:]
            work.append(t1)
            for c, dl, fac, new in _comm(op, ops[k - 1]):
                t2 = t.copy()
                t2.coef *= -c
                t2.ops = ops[:k - 1] + new + ops[k + 1:]
                t2.factors += fac
                if all(t2.delta(a, b) for a, b in dl):
                    work.append(t2)
            continue
        done.append(t)
    return done


def E(p, q):
    return ('E', p, q)


def dagger(ops):
    return [op if op[0] != 'E' else ('E', op[2], op[1])
            for op in reversed(ops)]


def fock_pieces():
    """F = sum_pq f_pq E_pq by space blocks: [(factors, ops)] (the
    active-active block as the opaque F)."""
    out = []
    for sp, sq in itertools.product('cav', repeat=2):
        if sp == sq == 'a':
            out.append(([], [('F',)]))
            continue
        p, q = dummy(sp), dummy(sq)
        out.append(([('f', (p, q))], [('E', p, q)]))
    return out


def hamiltonian_pieces():
    """The full H = sum h_pq E_pq + 1/2 sum (pq|rs)(E_pq E_rs - d_qr E_ps)
    (h: bare one-electron integrals over all correlated orbitals)."""
    out = []
    for sp, sq in itertools.product('cav', repeat=2):
        p, q = dummy(sp), dummy(sq)
        out.append((1., [('h1', (p, q))], [('E', p, q)]))
    for s4 in itertools.product('cav', repeat=4):
        p, q, r, s = (dummy(x) for x in s4)
        out.append((.5, [('g', (p, q, r, s))], [('E', p, q), ('E', r, s)]))
        if s4[1] == s4[2]:
            out.append((-.5, [('g', (p, q, q, s))], [('E', p, s)]))
    return out


def matrix_element(bra, ops_mid, ket, coef=1., factors=(), h_eigen=True):
    """<0| bra^+ (mid) ket |0> reduced, for operator lists bra and ket."""
    t = Term(coef, [], list(factors), dagger(bra) + list(ops_mid) + list(ket))
    return reduce_terms([t], h_eigen=h_eigen)


def simplify(terms):
    """Merge terms that differ only in coefficient (same structure after
    renaming dummies in order of appearance)."""
    acc = defaultdict(float)
    rep = {}
    for t in terms:
        names = {}

        def r(x):
            if not is_dummy(x):
                return x
            if x not in names:
                names[x] = ('_%d' % len(names), x[1])
            return names[x]
        key = (tuple(sorted((r(a), r(b)) for a, b in t.deltas)),
               tuple(sorted((n, tuple(r(x) for x in ix))
                            for n, ix in t.factors)),
               tuple((o[0],) + tuple(r(x) for x in o[1:]) for o in t.ops))
        acc[key] += t.coef
        rep[key] = key
    out = []
    for key, c in acc.items():
        if abs(c) > 1e-14:
            d, f, o = key
            out.append(Term(c, d, f, o))
    return out


def class_pattern(cls, tag=''):
    """(operators, free indices) of the excitation E_p1q1 E_p2q2 of a
    class (Andersson et al. 1990, Eq. 1; D in two halves D1, D2)."""
    t, u, v = ('t' + tag, 'a'), ('u' + tag, 'a'), ('v' + tag, 'a')
    i, j = ('i' + tag, 'c'), ('j' + tag, 'c')
    a, b = ('a' + tag, 'v'), ('b' + tag, 'v')
    return {
        'A': ([E(t, i), E(u, v)], [t, u, v, i]),
        'B': ([E(t, i), E(u, j)], [t, u, i, j]),
        'C': ([E(a, t), E(u, v)], [a, t, u, v]),
        'D1': ([E(a, i), E(t, u)], [a, i, t, u]),
        'D2': ([E(t, i), E(a, u)], [t, i, a, u]),
        'E': ([E(t, i), E(a, j)], [t, i, a, j]),
        'F': ([E(a, t), E(b, u)], [a, t, b, u]),
        'G': ([E(a, i), E(b, t)], [a, i, b, t]),
        'H': ([E(a, i), E(b, j)], [a, i, b, j]),
    }[cls]


PATTERNS = ('A', 'B', 'C', 'D1', 'D2', 'E', 'F', 'G', 'H')


def overlap_terms(P, Q):
    bra, _ = class_pattern(P, 'b')
    ket, _ = class_pattern(Q, 'k')
    return simplify(matrix_element(bra, [], ket))


def fock_terms(P, Q, with_e0=None):
    """<P| F |Q> (minus E0 <P|Q> if ``with_e0`` is a number)."""
    bra, _ = class_pattern(P, 'b')
    ket, _ = class_pattern(Q, 'k')
    terms = []
    for fac, ops in fock_pieces():
        terms += matrix_element(bra, ops, ket, factors=fac)
    if with_e0 is not None:
        terms += matrix_element(bra, [], ket, coef=-with_e0)
    return simplify(terms)


def rhs_terms(P):
    """<P| H |0> with the full Hamiltonian."""
    bra, _ = class_pattern(P, 'b')
    terms = []
    for c, fac, ops in hamiltonian_pieces():
        terms += matrix_element(bra, ops, [], coef=c, factors=fac)
    return simplify(terms)


def free_indices(P, tag):
    return class_pattern(P, tag)[1]


# ------------------------------------------------- Dyall H0 (FIC-NEVPT2)
def _swap(t, k):
    """ops[k] ops[k+1] = ops[k+1] ops[k] + [ops[k], ops[k+1]] (E's)."""
    ops = t.ops
    t1 = t.copy()
    t1.ops = ops[:k] + [ops[k + 1], ops[k]] + ops[k + 2:]
    out = [t1]
    for c, dl, fac, new in _comm(ops[k], ops[k + 1]):
        t2 = t.copy()
        t2.coef *= c
        t2.ops = ops[:k] + new + ops[k + 2:]
        t2.factors += fac
        if all(t2.delta(a, b) for a, b in dl):
            out.append(t2)
    return out


def _fold_one(t, z_ok=False, flipped=False):
    """A 4-E term with one ERI factor whose three summed indices sit on
    two of the operators -> terms with at most three E's plus one with
    the opaque two-index operator Y (or Z with ``z_ok``; ``fold_g4``)."""
    (gname, gi), = [f for f in t.factors if f[0] == 'g']
    gd = {x for x in gi if is_dummy(x)}
    inner = [k for k, o in enumerate(t.ops) if gd & set(o[1:])]
    if len(gd) != 3 or len(inner) != 2:
        raise NotImplementedError('4-E term %s' % (t,))
    # move the two ERI-carrying operators to the right end
    k = next((k for k in range(3) if k in inner and k + 1 not in inner),
             None)
    if k is not None:
        out = []
        for a in _swap(t, k):
            out += _fold_one(a, z_ok, flipped) if len(a.ops) == 4 else [a]
        return out
    ops = t.ops
    if set(ops[2][1:]) <= gd:          # W op on the left: swap the pair
        out = []
        for a in _swap(t, 2):
            out += _fold_one(a, z_ok, flipped) if len(a.ops) == 4 else [a]
        return out
    xop, wop = ops[2], ops[3]
    w, x = wop[1], wop[2]
    if not {w, x} <= gd:
        raise NotImplementedError('4-E term %s' % (t,))
    if {gi[0], gi[1]} == {w, x}:
        rest = gi[2:]
    elif {gi[2], gi[3]} == {w, x}:
        rest = gi[:2]
    else:
        raise NotImplementedError('exchange-type ERI in %s' % (t,))
    y = next(z for z in rest if z in gd)
    f = next(z for z in rest if z != y)
    if is_dummy(f):
        raise NotImplementedError('4-E term %s' % (t,))
    out = t.copy()
    out.factors = [fc for fc in t.factors if fc[0] != 'g']
    if xop[2] == y and not is_dummy(xop[1]):      # E_{x y}: Y
        out.ops = ops[:2] + [('Y', f, xop[1])]
    elif xop[1] == y and not is_dummy(xop[2]) and z_ok:     # E_{y x}: Z
        out.ops = ops[:2] + [('Z', f, xop[2])]
    elif xop[1] == y and not is_dummy(xop[2]) and not flipped:
        # <c| A B E_yx W_fy |c> = <c| W_fy E_xy B+ A+ |c> (real c and
        # orbitals, W_fy+ = W_fy): refolded, the pair arrives as E_xy W_fy,
        # a Y string; the commutators on the way are 3-E terms
        t2 = t.copy()
        t2.ops = dagger(ops)
        return _fold_one(t2, flipped=True)
    else:
        raise NotImplementedError('4-E term %s' % (t,))
    return [out]


def fold_g4(terms, z_ok=False):
    """Rewrite terms <E E E E> g with the ERI summed over three indices of
    two of the E's (Dyall H0, classes A and C) as <E E E> g terms plus
    <E_ab E_cd Y_{f x}> with (real orbitals)

        Y_{f x} = sum_y E_{x y} W_{f y},   Z_{f x} = sum_y E_{y x} W_{f y},
        W_{f y} = sum_{w z} (w z|f y) E_{w z},

    so that no 4-RDM is needed: the strings are <T_ba| E_cd |Y> with the
    vectors Y|c> (the f3ca/f3ac intermediates of SC-NEVPT2).  A pair that
    folds to Z, <c| A B Z_fx |c>, is transposed first, <c| W_fy E_xy B+
    A+ |c>, and comes out as <B+ A+ Y_fx> (plus 3-E terms): one family of
    vectors fewer for ``caspt2_gpu.dyall_strings``.  ``z_ok`` keeps the
    Z strings instead."""
    out = []
    for t in terms:
        if len(t.ops) >= 4 and any(f[0] == 'g' for f in t.factors):
            out += _fold_one(t, z_ok)
        else:
            out.append(t)
    return simplify(out)


def dyall_terms(P, Q, h_eigen=False):
    """<P| H |Q> with the active Hamiltonian H (core-dressed one-electron
    integrals 'h', active ERIs 'g'), 4-E terms folded (``fold_g4``).
    Dyall's H0 - E0 is this - eH <P|Q> + (Delta of the external Fock)
    <P|Q> for canonical core and virtual orbitals.  Unless ``h_eigen``,
    an H next to |0> is kept (strings <H E..>) rather than replaced by
    eH: a CI vector converged to 1e-6 in the residual otherwise moves an
    excited state's E2 by 1e-7 Eh."""
    bra, _ = class_pattern(P, 'b')
    ket, _ = class_pattern(Q, 'k')
    return fold_g4(simplify(matrix_element(bra, [("H",)], ket,
                                           h_eigen=h_eigen)))


_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
# terms whose largest operand or output has at least this many elements
# go through cuTENSOR (``_accumulate``); 0 sends every cupy term there
CUTENSOR_MIN = 1 << 18
_FLOP_RATIO = 256


def _cutensor():
    """(cupyx.cutensor, minimal-workspace preference) or None."""
    try:
        from cupy_backends.cuda.libs import cutensor as lib
        from cupyx import cutensor
    except ImportError:
        return None
    return cutensor, lib.WORKSPACE_MIN


def _accumulate(result, coef, subs, arrs, out):
    """result[out] += coef * einsum(subs -> out, arrs) on the GPU: the
    largest operand goes to one cuTENSOR contraction (beta = 1) against
    the einsum of the others, so it is never transposed and no
    temporary of the result's size is made.  False if the term does not
    fit: diagonal of the large operand, nothing else, more than
    ``_FLOP_RATIO`` flops per element moved (the einsum of the others
    an outer product the large one could have been contracted with
    first), cupy without cuTENSOR."""
    import cupy as cp
    if len(arrs) < 2 or not out:
        return False
    arrs = [cp.asarray(a) for a in arrs]
    k = max(range(len(arrs)), key=lambda i: arrs[i].size)
    big, sb = arrs[k], subs[k]
    if big.size == 0 or result.size == 0:       # adds nothing
        return True
    moved = big.size + result.size
    if moved < CUTENSOR_MIN or len(set(sb)) != len(sb):
        return False
    rest = [i for i in range(len(arrs)) if i != k]
    have = ''.join(subs[i] for i in rest)
    need = set(out) | set(sb)
    s_out = ''.join(sorted(set(have) & need, key=have.index))
    if not s_out or set(out) - set(s_out) - set(sb):
        return False
    dim = {c: n for sx, a in zip(subs, arrs) for c, n in zip(sx, a.shape)}
    if np.prod([float(dim[c]) for c in set(s_out) | set(sb) | set(out)]) \
            > _FLOP_RATIO * moved:
        return False
    if _cutensor() is None:
        return False
    ct, ws = _cutensor()
    if len(rest) == 1 and subs[rest[0]] == s_out:
        small = arrs[rest[0]]
    else:
        small = cp.einsum(','.join(subs[i] for i in rest) + '->' + s_out,
                          *[arrs[i] for i in rest], optimize=True)
    # cuTENSOR takes strided operands: a cut slice of the large one is
    # used in place
    ct.contraction(float(coef), cp.ascontiguousarray(small), tuple(s_out),
                   big, tuple(sb), 1.0, result, tuple(out), ws_pref=ws)
    return True


def contract_terms(terms, out, data, inputs=(), result=None, restrict=None,
                   pair=None):
    """sum over ``terms`` as a dense tensor over the ``out`` indices, with
    each (indices, array) of ``inputs`` multiplied in and its indices
    summed (added to ``result`` in place if given).  Kronecker deltas
    become shared einsum letters; an ERI factor is (pq|rs) = sum_P
    L_pq^P L_rs^P when ``data.L`` is given.

    ``restrict`` {index: slice} limits output or input indices to a
    range: ``result`` and the inputs come with those axes already cut;
    every other tensor, and an output axis tied to a restricted index by
    a delta, is cut here (the H class a block of virtuals at a time).

    ``data`` provides: xp (numpy or cupy), dims {space: n}, off {space:
    offset in the correlated orbitals}, tensors {'f', 'h1', 'h': array},
    eH, string(kinds) -> active tensor, and optionally eri (full) or
    L(sp1, sp2) -> (n1, n2, naux).  Strings between two states carry
    their overlap under the key () (``data.strings``), multiplied into
    the terms without active operators.

    ``pair`` (bra, ket), two indices of a space of states: every string
    of ``data`` carries two leading state axes (and () the overlap
    matrix), labelled with them -- all pairs of states in one call
    (multistate, ``mrpt2_multistate``)."""
    xp = data.xp
    dims = data.dims
    restrict = restrict or {}

    def size(x):
        if x in restrict:
            return len(range(*restrict[x].indices(dims[x[1]])))
        return dims[x[1]]
    if result is None:
        result = xp.zeros([size(x) for x in out])
    out_set = set(out)
    for t in terms:
        parent = {}

        def find(x):
            while parent.get(x, x) != x:
                x = parent[x]
            return x
        explicit = []
        for a, b in t.deltas:
            if a in out_set and b in out_set:
                explicit.append((a, b))
            else:
                ra, rb = find(a), find(b)
                if ra != rb:
                    # keep an output index as the representative
                    if rb in out_set:
                        ra, rb = rb, ra
                    parent[rb] = ra
        letters = iter(_LETTERS)
        lab = {}

        def L(x):
            r = find(x)
            if r not in lab:
                lab[r] = next(letters)
            return lab[r]
        subs, arrs = [], []
        # two output indices tied through a summed one: an explicit delta
        out_lab = []
        seen = {}
        for x in out:
            r = find(x)
            if r in seen:
                explicit.append((seen[r], x))
                out_lab.append(None)
            else:
                seen[r] = x
                out_lab.append(L(x))
        extra = {}
        for k, x in enumerate(out):
            if out_lab[k] is None:
                extra[x] = next(letters)
                out_lab[k] = extra[x]

        def LO(x):
            return extra.get(x) or L(x)
        for a, b in explicit:
            subs.append(LO(a) + LO(b))
            arrs.append(xp.eye(dims[a[1]]))
        for name, ix in t.factors:
            if name == 'eH':
                subs.append('')
                arrs.append(xp.asarray(data.eH))
            elif name == 'g' and getattr(data, 'L', None) is not None:
                p = next(letters)
                subs.append(L(ix[0]) + L(ix[1]) + p)
                arrs.append(data.L(ix[0][1], ix[1][1]))
                subs.append(L(ix[2]) + L(ix[3]) + p)
                arrs.append(data.L(ix[2][1], ix[3][1]))
            else:
                full = data.eri if name == 'g' else data.tensors[name]
                if name == 'h':           # active-only tensor
                    sl = tuple(slice(None) for _ in ix)
                else:
                    sl = tuple(slice(data.off[x[1]],
                                     data.off[x[1]] + dims[x[1]])
                               for x in ix)
                subs.append(''.join(L(x) for x in ix))
                arrs.append(full[sl])
        kinds = tuple(o[0] for o in t.ops)
        eidx = [x for o in t.ops for x in o[1:]]
        sp = '' if pair is None else L(pair[0]) + L(pair[1])
        if kinds:
            subs.append(sp + ''.join(L(x) for x in eidx))
            arrs.append(data.string(kinds))
        elif pair is not None or () in getattr(data, 'strings', ()):
            # <bra|ket> != 1
            subs.append(sp)
            arrs.append(xp.asarray(data.string(())))
        n_own = len(subs)
        for ix, arr in inputs:
            subs.append(''.join(L(x) for x in ix))
            arrs.append(arr)
        res_t = result
        if restrict:
            cut = {}
            for x, sl in restrict.items():
                c = LO(x) if x in out_set else L(x)
                if cut.setdefault(c, sl) != sl:
                    raise NotImplementedError('two ranges on one index')
            for k, sx in enumerate(subs):
                pre = inputs[k - n_own][0] if k >= n_own else ()
                sel = tuple(cut[c] if c in cut and not
                            (pre and pre[p] in restrict) else slice(None)
                            for p, c in enumerate(sx))
                if any(c in cut for c in sx):
                    arrs[k] = arrs[k][sel]
            res_t = result[tuple(
                cut[out_lab[k]] if out_lab[k] in cut and x not in restrict
                else slice(None) for k, x in enumerate(out))]
        used = set(''.join(subs))
        keep = [k for k in range(len(out)) if out_lab[k] in used]
        if xp is not np and keep:
            # on the GPU a term without some output indices goes to a
            # smaller tensor, broadcast into the result afterwards
            if len(keep) == len(out):
                if _accumulate(res_t, t.coef, subs, arrs,
                               ''.join(out_lab)):
                    continue
            else:
                tmp = xp.zeros([res_t.shape[k] for k in keep])
                if _accumulate(tmp, t.coef, subs, arrs,
                               ''.join(out_lab[k] for k in keep)):
                    res_t += tmp.reshape([res_t.shape[k] if k in keep
                                          else 1 for k in range(len(out))])
                    continue
        for k, x in enumerate(out):
            if out_lab[k] not in used:      # the term does not depend on x
                subs.append(out_lab[k])
                arrs.append(xp.ones(res_t.shape[k]))
        res = xp.einsum(','.join(subs) + '->' + ''.join(out_lab), *arrs,
                        optimize=True) if subs else xp.asarray(1.)
        res_t += t.coef * res
    return result


# --------------------------------------------------------------- numerics
class ActiveData:
    """Numbers for :func:`evaluate` on a small active space: the CAS
    vector, dense E_pq / F / H matrices in the CI space, and the Fock, h
    and ERI tensors over the correlated orbitals."""

    def __init__(self, ncore, ncas, nvir, ci, nelecas, fock, heff_act,
                 eri, h1=None):
        from electrolites.mrpt2_ref import FullSpace
        self.dims = {'c': ncore, 'a': ncas, 'v': nvir}
        self.off = {'c': 0, 'a': ncore, 'v': ncore + ncas}
        sp = FullSpace(ncas, nelecas)
        nd = sp.na * sp.nb
        eye = np.eye(nd).reshape(nd, sp.na, sp.nb)
        self.Emat = np.zeros((ncas, ncas, nd, nd))
        for p in range(ncas):
            for q in range(ncas):
                self.Emat[p, q] = sp.apply(p, q, eye).reshape(nd, nd).T
        s = slice(ncore, ncore + ncas)
        self.Fmat = np.einsum('pq,pqij->ij', fock[s, s], self.Emat)
        ga = eri[s, s, s, s]
        self.Hmat = (np.einsum('pq,pqij->ij', heff_act, self.Emat)
                     + .5 * np.einsum('pqrs,pqik,rskj->ij', ga, self.Emat,
                                      self.Emat)
                     - .5 * np.einsum('pqqs,psij->ij', ga, self.Emat))
        self.c = ci.ravel()
        self.eH = self.c @ self.Hmat @ self.c
        self.tensors = {'f': fock, 'g': eri, 'h': heff_act,
                        'h1': h1 if h1 is not None else fock}
        self._cache = {}

    def _pair_op(self, k):
        """E_pq, or ``fold_g4``'s Y_fx / Z_fx, as (n, n, nd, nd)."""
        if k == 'E':
            return self.Emat
        if k not in self._cache:
            s = slice(self.off['a'], self.off['a'] + self.dims['a'])
            g = self.tensors['g'][s, s, s, s]
            em = self.Emat
            # W_fy = sum_wz (wz|fy) E_wz
            w = np.einsum('wzfy,wzij->fyij', g, em)
            sub = 'xyij,fyjk->fxik' if k == 'Y' else 'yxij,fyjk->fxik'
            self._cache[k] = np.einsum(sub, em, w)
        return self._cache[k]

    def string(self, kinds):
        """<c| O_1 ... O_k |c> as a tensor over the operators' indices,
        for kinds a tuple of 'E', 'F', 'H', 'Y', 'Z'."""
        if kinds in self._cache:
            return self._cache[kinds]
        n = self.dims['a']
        v = self.c[None, :]          # (index tuples..., nd)
        shape = []
        for k in reversed(kinds):
            if k in 'EYZ':
                v = np.einsum('pqij,...j->...pqi', self._pair_op(k), v)
                v = np.moveaxis(v, (-3, -2), (0, 1))
                shape = [n, n] + shape
            else:
                m = self.Fmat if k == 'F' else self.Hmat
                v = np.einsum('ij,...j->...i', m, v)
        out = np.einsum('...i,i->...', v, self.c)
        out = out.reshape(shape) if shape else out.reshape(())
        self._cache[kinds] = out
        return out


def evaluate(terms, free, data):
    """Dense tensor over the ``free`` indices (list of (name, space))."""
    dims = data.dims
    letters = iter('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
    out = np.zeros([dims[x[1]] for x in free])
    for t in terms:
        lab = {}

        def L(x):
            if x not in lab:
                lab[x] = next(letters)
            return lab[x]
        letters = iter('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
        subs, arrs = [], []
        for a, b in t.deltas:
            subs.append(L(a) + L(b))
            arrs.append(np.eye(dims[a[1]]))
        for name, ix in t.factors:
            if name == 'eH':
                subs.append('')
                arrs.append(np.asarray(data.eH))
                continue
            full = data.tensors[name]
            if name == 'h':           # active-only tensor
                sl = tuple(slice(None) for _ in ix)
            else:
                sl = tuple(slice(data.off[x[1]], data.off[x[1]] + dims[x[1]])
                           for x in ix)
            subs.append(''.join(L(x) for x in ix))
            arrs.append(full[sl])
        kinds = tuple(o[0] for o in t.ops)
        eidx = [x for o in t.ops for x in o[1:]]
        subs.append(''.join(L(x) for x in eidx))
        arrs.append(data.string(kinds))
        used = set(''.join(subs))
        for x in free:
            if L(x) not in used:          # the term does not depend on x
                subs.append(lab[x])
                arrs.append(np.ones(dims[x[1]]))
        res = np.einsum(','.join(subs) + '->' + ''.join(lab[x] for x in free),
                        *arrs, optimize=True)
        out += t.coef * res
    return out
