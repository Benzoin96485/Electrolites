"""Direct active determinant exponentials and full spin ladders for methylene."""
from itertools import combinations, product

import numpy as np
from numpy.testing import assert_allclose
from pyscf.fci import cistring
from scipy import sparse


def _cluster(links, singles, doubles):
    """Single-spin excitation operators and the corresponding terms of T."""
    no, nv = singles.shape
    ops = {}
    n = len(links)
    out = sparse.csr_matrix((n, n))
    for i, a in product(range(no), range(nv)):
        col, k = np.where((links[:, :, 0] == no+a) & (links[:, :, 1] == i))
        dest, sign = links[col, k, 2:].T
        op = sparse.csr_matrix((sign, (dest, col)), shape=(n, n))
        ops[i, a] = op
        out += singles[i, a]*op
    for (i, j), (a, b) in product(combinations(range(no), 2), combinations(range(nv), 2)):
        out += doubles[i, j, a, b]*(ops[i, a] @ ops[j, b])
    return out, ops


def _columns(no, nb, n, strings):
    """One signed determinant per lowering basis vector, in packed order."""
    ref = (1 << no)-1 + (((1 << nb)-1) << n)
    loc = {int(x): i for i, x in enumerate(strings)}

    def locate(*indices):
        x, sign = ref, 1
        for i in indices:
            sign *= (-1)**(x & ((1 << i)-1)).bit_count()
            x ^= 1 << i
        return loc[x % (1 << n)]*len(strings)+loc[x >> n], sign

    occ, vir = range(no), range(no, n)
    other, ext = range(n, n+nb), range(n+nb, 2*n)
    for i, a in product(occ, ext):
        yield locate(i, a)
    for i, j, a, b in product(occ, occ, ext, vir):
        if i > j:
            yield locate(i, j, b, a)
    for i, j, a, b in product(occ, other, ext, ext):
        if a > b:
            yield locate(i, j, b, a)


def _ladder(strings, nmo, create):
    """Single-spin creation/destruction from frozen to unrestricted strings."""
    count = int(strings[0]).bit_count()
    targets = cistring.make_strings(range(nmo), count + (1 if create else -1))
    for i in range(nmo):
        bit = 1 << i
        col, = np.where((strings & bit == 0) == create)
        row = np.searchsorted(targets, strings[col] ^ bit)
        signs = [(-1)**int(x & (bit-1)).bit_count() for x in strings[col]]
        yield sparse.csr_matrix((signs, (row, col)), shape=(len(targets), len(strings)))


def explicit(mc, left, right):
    """Columns in the lowering sector for a triplet with a shared frozen core."""
    n, other = mc.nmo
    na, nb = mc.nocc
    assert n == other and na == nb+2
    m = na - 1
    strings = cistring.make_strings(range(n), m)
    links = cistring.gen_linkstr_index(range(n), m)
    dim = len(strings)**2
    a, alpha = _cluster(links, mc.t1[0], mc.t2[0])
    b, beta = _cluster(links, mc.t1[1], mc.t2[2])
    t = sparse.kronsum(b, a, format='csr')
    for (i, v), op in alpha.items():
        other_spin = sum(mc.t2[1][i, j, v, w]*q for (j, w), q in beta.items())
        t += sparse.kron(op, other_spin, format='csr')

    addr, phase = np.array(list(_columns(na, nb, n, strings))).T

    def expansion(rows, generator):
        term = np.zeros((dim, rows.shape[1]))
        term[addr] = phase[:, None]*rows
        out = term.copy()
        for k in range(1, na+nb+1):
            term = (generator @ term)/k
            out += term
        return out

    bra = expansion(left, -t.T)
    ket = expansion(right, t)
    assert_allclose(bra.T @ ket, np.eye(left.shape[1]), atol=1e-10)

    # Restore frozen occupied bits before either ladder acts. Both target
    # spin counts coincide. The global spin-string parity cancels in S^2.
    core = mc.frozen
    occupied = (strings << core) | ((1 << core)-1)
    cross = mc.mo_coeff[0].T @ mc.mol.intor_symmetric('int1e_ovlp') @ mc.mo_coeff[1]
    add, remove = (list(_ladder(occupied, n+core, flag)) for flag in (True, False))
    blocks = []
    for x, y in ((add, remove), (remove, add)):
        state = np.column_stack((bra, ket))
        out = np.zeros((x[0].shape[0]*y[0].shape[0], state.shape[1]))
        for line, weights in zip(x, cross):
            dual = sum(c*op for c, op in zip(weights, y))
            out += sparse.kron(line, dual, format='csr') @ state
        first, second = np.hsplit(out, 2)
        blocks.append(first.T @ second)
    return dim, blocks
