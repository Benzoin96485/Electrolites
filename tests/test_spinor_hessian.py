"""Full spinor Cartesian Hessians and nuclear response in a moving AO metric."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_hessian as bench
from electrolites import spinor_hessian as sh, x2c_spinor as sp
from electrolites._spinor_second import _quartets


@pytest.fixture(scope='module')
def ref():
    return sp.solve(bench.molecule('water'), light_speed=12., origin=(.2, .3, -.5),
                    field=(.003, -.002, .001), conv_tol_grad=1.e-11)


@pytest.mark.parametrize('label', ['H2+', 'HeH', 'cart', 'LiH', 'water'])
def test_displaced(label):
    r = bench.check(label)
    assert max(r[k] for k in ['interaction', 'metric', 'one']) < 5.e-9
    assert max(r['total'], r['dipole'], r.get('density', 0.)) < 8.e-8
    assert max(r['symmetry'], r['reciprocal'], r['translation'], r['idempotency']) < 1.e-9


@pytest.mark.parametrize('label', ['HeH', 'H2+'])
def test_spherical_dhf(label):
    assert bench.dhf(label)['error'] < 1.e-6


def test_rhf_limit():
    err = bench.nonrelativistic()
    assert_allclose(np.array(err[:-1])/err[1:], 4., atol=.01)
    assert err[-1] < 1.e-5


def test_subsets_and_raw_idempotency(ref):
    a = ref.hessian(components=True)
    ix = [2, 0]
    b = sh.kernel(ref, ix, components=True)
    assert b.atoms == b.response.atoms == tuple(ix)
    for key in ['one', 'interaction', 'metric', 'relaxation', 'nuclear', 'total']:
        assert_allclose(getattr(a, key)[ix][:, ix], getattr(b, key), atol=1.e-10)
    assert_allclose(b.total, b.total.transpose(1, 0, 3, 2), atol=1.e-13)
    assert_allclose(a.response.rkb_density.sum(0), 0., atol=1.e-10)
    s = np.linalg.inv(ref._system.ao)
    s = s.T@s
    d, dd = ref.rkb_density, a.response.rkb_density
    assert_allclose(d@s@dd+dd@s@d+d@a.response.metric@d, dd, atol=1.e-11)
    assert_allclose(a.response.fock, a.response.fock.conj().swapaxes(-1, -2), atol=1.e-11)
    assert_allclose(ref.nuclear_response([0]).dipole, a.response.dipole[:1], atol=1.e-11)


def test_one_center():
    m = bench.molecule('H')
    ref = sp.solve(m, light_speed=12., field=(.003, .002, .001))
    r = ref.hessian(components=True)
    assert r.response.nullity == 2
    assert_allclose(r.total, 0., atol=1.e-10)
    assert_allclose(r.response.dipole, 0., atol=1.e-10)


def test_shell_split():
    loc = [0, 1, 4, 5]
    x = np.zeros((5,)*4, dtype=int)
    pieces = list(_quartets(loc, [(0, 3)]*4, 1, 3**4))
    assert len(pieces) == 3**4
    for _, slices in pieces:
        x[slices] += 1
    assert np.all(x == 1)
    with pytest.raises(MemoryError, match='quartet'):
        list(_quartets(loc, [(1, 2)]*4, 1, 80))


def test_guard(ref):
    with pytest.raises(MemoryError, match='response'):
        ref.hessian(max_memory=.02)
    for atoms in ((0, 0), [-1], [3], []):
        with pytest.raises(ValueError):
            ref.nuclear_response(atoms)
    with pytest.raises(TypeError):
        ref.hessian(components=1)
    with pytest.raises(TypeError):
        sh.response(object())
    with pytest.raises(TypeError):
        sh.kernel(object())
