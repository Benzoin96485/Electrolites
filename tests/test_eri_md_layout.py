"""Hermite table and tile invariants without a CUDA installation."""
from math import comb

import numpy as np
import pytest

from electrolites import _eri_md_layout as layout


@pytest.mark.parametrize('a', range(5))
@pytest.mark.parametrize('b', range(5))
def test_cartesian_order_and_separable_map(a, b):
    x, y, h = layout.powers(a), layout.powers(b), layout.hermite(a+b)
    assert len(x) == comb(a+2, 2) and len(h) == comb(a+b+3, 3)
    assert tuple(sorted(x, reverse=True)) == x
    table = layout.expansion(a, b)
    shape = (3, a+1, b+1, a+b+1)
    for row, (q, p) in enumerate((q, p) for q in y for p in x):
        axes, bra, ket, power = np.unravel_index(table[row], shape)
        assert np.all(axes == [0, 1, 2])
        assert np.all(bra == p) and np.all(ket == q)
        assert np.array_equal(power, h)


@pytest.mark.parametrize('a,b', [(0, 0), (1, 4), (3, 6), (6, 6), (8, 8)])
def test_hermite_recursion_and_phase(a, b):
    h = np.array(layout.hermite(a+b))
    rule = layout.recurrence(a+b)
    for i, (parent, second, k, n) in enumerate(rule[1:], 1):
        assert parent < i and second < i
        assert n == h[i, k]-1
        assert np.array_equal(h[parent]+np.eye(3)[k], h[i])
        if n:
            assert np.array_equal(h[second]+2*np.eye(3)[k], h[i])
    left, right = np.array(layout.hermite(a)), np.array(layout.hermite(b))
    m = layout.coupling(a, b)
    assert np.array_equal(h[abs(m)-1], left[:, None]+right[None, :])
    assert np.all(np.sign(m) == (-1)**right.sum(axis=1))


def test_tile_bounds():
    rng = np.random.default_rng(11233)
    split = False
    for _ in range(700):
        a, b = rng.integers(1, [124, 93, 166, 226], size=(2, 4)).tolist()
        limit = int(rng.integers(4 << 20, 192 << 20))
        left, right, p, q = layout.tiles((a, b), limit)
        assert 1 <= left <= a[0] and 1 <= right <= b[0]
        assert 1 <= p <= a[1] and 1 <= q <= b[1]
        split |= p < a[1] or q < b[1]
        x, y = a[2]*p, b[2]*q
        z = max(x*y+a[3]*y, 2*a[3]*y+a[3]*b[3])
        assert 8*(left*x*a[3]+right*y*b[3]+left*right*z) <= limit
    assert split
    with pytest.raises(MemoryError):
        layout.tiles(((1, 6, 5, 2), (2, 2, 4, 8)), 10)


@pytest.mark.parametrize('cutoff', [-100., -3., -2.99, -2., -1., 0., 1.])
def test_prefix_screen(cutoff):
    a = np.array([0, 2, 2, 4, 5]), np.array([0., -1., -2., -3.])
    b = np.array([0, 3, 5, 6, 6]), np.array([0., -1., -2., -3.])
    flags = np.zeros((5, 6), dtype=int)
    for n, start, end in layout.screened(a, b, cutoff):
        flags[:n, start:end] += 1
    x, y = [np.repeat(values, np.diff(ends)) for ends, values in (a, b)]
    assert np.array_equal(flags, x[:, None]+y >= cutoff)
