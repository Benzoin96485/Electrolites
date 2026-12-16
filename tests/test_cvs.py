"""Check compact CVS projectors by zeroing unpacked PySCF amplitudes."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_raises
from pyscf.cc import eom_rccsd as rhf, eom_uccsd as uhf

from electrolites import cvs


def _reference(unrestricted):
    # Omit an interior occupied orbital and a virtual. The full and
    # active column indices of the second selected core differ.
    mask = np.array([1, 0, 1, 1, 1, 1, 0, 1, 1], bool)
    if unrestricted:
        return SimpleNamespace(nocc=(4, 3), nmo=(7, 7),
                               get_frozen_mask=lambda: (mask, mask))
    return SimpleNamespace(nocc=4, nmo=7, get_frozen_mask=lambda: mask)


def _check(p, pack, singles, doubles):
    expected = pack(singles, doubles)
    vec = np.arange(1., p.full_size+1)
    assert_array_equal(p.indices, np.flatnonzero(expected))
    assert_array_equal(p.expand(p.restrict(vec)), expected)
    assert_array_equal(p.restrict(p.expand(np.stack([expected[p.indices]]*2))),
                       np.stack([expected[p.indices]]*2))
    for a in (doubles if isinstance(doubles, tuple) else (doubles,)):
        a[:] = 0
    assert_array_equal(p.indices[p.singles], np.flatnonzero(pack(singles, doubles)))


def test_restricted():
    c = _reference(False)
    hole = np.array([True, False, True, False])
    for sector in ('IP', 'EE'):
        p = cvs.space(c, [0, 3], sector)
        vec = np.arange(1., p.full_size+1)
        unpack = getattr(rhf, 'vector_to_amplitudes_'+sector.lower())
        pack = getattr(rhf, 'amplitudes_to_vector_'+sector.lower())
        r1, r2 = unpack(vec, c.nmo, c.nocc)
        r1[~hole] = 0
        r2[~(hole[:, None] | hole)] = 0
        _check(p, pack, r1, r2)
        whole = cvs.space(c, [0, 2, 3, 4], sector)
        assert_array_equal(whole.indices, np.arange(p.full_size))
    rng = np.random.default_rng(43)
    left, right = rng.normal(size=(2, p.full_size))
    dual = cvs._singlet_dual(right[None], 4, 3)[0]
    a, b = unpack(left, 7, 4)
    x, y = unpack(right, 7, 4)
    assert_allclose(left @ dual, 2*np.vdot(a, x) + np.vdot(b, 2*y-y.swapaxes(2, 3)))


def test_unrestricted():
    c = _reference(True)
    core = {'alpha': [0, 3], 'beta': 2}
    a = np.array([True, False, True, False])
    b = np.array([False, True, False])
    for spin in (None, 'alpha', 'beta'):
        p = cvs.space(c, core, 'IP', spin)
        vec = np.arange(1., p.full_size+1)
        r1, r2 = uhf.vector_to_amplitudes_ip(vec, c.nmo, c.nocc)
        r1[0][~a | (spin == 'beta')] = 0
        r1[1][~b | (spin == 'alpha')] = 0
        for block, i, j, net in zip(r2, (a, b, a, b), (a, a, b, b),
                                    ('alpha', 'beta', 'alpha', 'beta')):
            block[~(i[:, None] | j)] = 0
            if spin and spin != net:
                block[:] = 0
        _check(p, uhf.amplitudes_to_vector_ip, r1, r2)
    p = cvs.space(c, core, 'EE')
    vec = np.arange(1., p.full_size+1)
    r1, r2 = uhf.vector_to_amplitudes_ee(vec, c.nmo, c.nocc)
    r1[0][~a], r1[1][~b] = 0, 0
    for block, i, j in zip(r2, (a, a, b), (a, b, b)):
        block[~(i[:, None] | j)] = 0
    _check(p, uhf.amplitudes_to_vector_ee, r1, r2)
    p = cvs.space(c, {'alpha': 0}, spin='beta')
    assert p.size == c.nocc[1] * (c.nmo[0]-c.nocc[0]) and len(p.singles) == 0
    for kind in ('IP', 'EE'):
        joined = cvs.space(c, 0, kind)
        assert_array_equal(cvs.space(c, iter([0]), kind).indices, joined.indices)
        one = cvs.space(c, {'alpha': 0}, kind)
        two = cvs.space(c, {'beta': 0}, kind)
        assert_array_equal(joined.indices, np.union1d(one.indices, two.indices))


def test_invalid():
    c = _reference(True)
    for bad in (None, [], -1, 1, 5, 99, [0, 0], True, 0., '0',
                {'alpah': 0}, {'alpha': [], 'beta': []}):
        assert_raises(ValueError, cvs.space, c, bad)
    assert_raises(ValueError, cvs.space, c, 0, 'EA')
    assert_raises(ValueError, cvs.space, c, 0, 'EE', 'alpha')
    assert_raises(ValueError, cvs.space, c, 0, 'IP', 'gamma')
    assert_raises(ValueError, cvs.space, _reference(False), 0, spin='alpha')
    assert_raises(ValueError, cvs.space, _reference(False), {'alpha': 0})
    p = cvs.space(c, 0)
    assert_raises(ValueError, p.expand, np.zeros(p.full_size))
    assert_raises(ValueError, p.restrict, np.zeros(p.size))


if __name__ == '__main__':
    test_restricted()
    test_unrestricted()
    test_invalid()
    print('all passed')
