"""Gauge and balance derivatives for a one-electron Kramers pair."""
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from scipy.spatial.transform import Rotation

from benchmarks import spinor_magnetic_balance as ref
from electrolites import _spinor_magnetic_curvature as mc, spinor_magnetism as sm


CHOICES = list(product(['common', 'london'], ['rkb', 'rmb']))


@pytest.mark.parametrize('gauge,balance', CHOICES)
def test_quadrature(gauge, balance):
    r = ref.real_space('H2+', gauge=gauge, balance=balance, grid=(45, 194))
    assert r['energy'] < 5.e-6
    assert r['chi'] < 8.e-6
    assert r['shielding'] < 1.e-7


def test_point_moment():
    r = ref.real_space('H', exponent='point', grid=(40, 110))
    assert r['chi'] < 1.e-8
    assert r['shielding'] < 2.e-11


@pytest.mark.parametrize('key', ['H', 'H3', 'H2+', 'HeH', 'LiH'])
def test_nr_limit(key):
    r = ref.extrapolate(key)
    for k in ('chi', 'sigma'):
        assert r[k][-1] < 2.e-11
        assert r[k][1] < .07*r[k][0]


@pytest.mark.parametrize('cart,pair', [(True, 0), (False, 0), (False, 1)])
@pytest.mark.parametrize('gauge,balance', CHOICES)
def test_covariance(cart, pair, gauge, balance):
    m = gto.M(atom='He .2 -.3 -.7; H .82 .23 .02', charge=2, spin=1,
              basis='6-31g**', nucmod='gauss', cart=cart, verbose=0)
    # A nonspecial rotation mixes all Cartesian powers, including products
    # such as x*p_y and y*p_x of a differentiated shell.
    rot = Rotation.from_rotvec((.1, 1.7, .49)).as_matrix()
    shift = np.array([1.1, -.1, .56])
    m2 = m.set_geom_(m.atom_coords()@rot+shift, unit='Bohr', inplace=False)
    kw = dict(pair=pair, gauge=gauge, balance=balance, light_speed=12.)
    x = sm.one_electron(m, atoms=(1, 0), **kw)
    y = sm.one_electron(m2, **kw)
    assert x.gauge == gauge and x.balance == balance
    assert (x.origin is None) == (gauge == 'london')
    assert_allclose(x.energy, y.energy, atol=3.e-12, rtol=0.)
    for a, b in zip((x, x.direct, x.negative, x.electronic),
                    (y, y.direct, y.negative, y.electronic), strict=True):
        assert_allclose(a.magnetizability, a.magnetizability.T, atol=2.e-14, rtol=0.)
        assert_allclose(rot.T@a.magnetizability@rot, b.magnetizability,
                        atol=3.e-11, rtol=1.e-11)
        assert_allclose(rot.T@a.shielding@rot, b.shielding[::-1],
                        atol=2.e-12, rtol=1.e-11)
    for key in ['magnetizability', 'shielding']:
        total = sum(getattr(a, key) for a in [x.electronic, x.negative, x.direct])
        assert_allclose(getattr(x, key), total, atol=1.e-15)
        if gauge == 'common' and balance == 'rkb':
            assert_allclose(getattr(x.direct, key), 0.)


@pytest.mark.parametrize('cart', [False, True])
def test_raised_basis(cart):
    m = gto.M(atom='He .12 .31 -.6; H .23 .44 .27', spin=1, charge=2, cart=cart,
              basis={'He': [[0, [2., 1.]], [4, [.64, 1.]]], 'H': [[0, [1., 1.]]]},
              verbose=0)
    rng = np.random.default_rng(2)
    grid = rng.normal(size=(20, 3))
    aux, _, p = mc._project(m, rng.normal(size=(4*m.nao, 2)))
    maps = mc._maps(aux, None)
    raised, _, centers, _ = maps
    n1 = raised.ao_loc_nr()[2*aux.nbas]
    v, dv, ddv = mc._expand(np, maps, n1, p[1])
    ao = raised.eval_gto('GTOval_cart', grid)
    phase = -.5j*np.cross(centers[None], grid[:, None])
    base = ao[:, :aux.nao]
    for i in range(3):
        assert_allclose(ao[:, :n1] @ dv[i], (base*phase[..., i]) @ v, atol=2.e-14)
        for j in range(3):
            target = (base*phase[..., i]*phase[..., j]) @ v
            assert_allclose(ao @ ddv[i, j], target, atol=2.e-14)
    r = sm.one_electron(m, gauge='london', balance='rmb', atoms=[])
    assert r.shielding.shape == (0, 3, 3)
    assert np.isfinite(r.isotropic)


@pytest.mark.parametrize('balance', ['rkb', 'rmb'])
def test_single_center(balance):
    m = ref.molecule('H')
    x = sm.one_electron(m, balance=balance, gauge='london')
    y = sm.one_electron(m, balance=balance, gauge='common')
    assert_allclose(y.shielding, x.shielding, atol=1.e-14)
    assert_allclose(y.magnetizability, x.magnetizability, atol=1.e-13)
    if balance == 'rmb':
        assert abs(x.direct.isotropic) > .01
        assert abs(x.direct.isotropic_ppm[0]) > 1.


def test_arguments():
    m = ref.molecule('H2+')
    with pytest.raises(ValueError, match='common origin'):
        sm.one_electron(m, origin=np.zeros(3), gauge='london')
    for kw in (dict(balance='none'), dict(gauge='rmb')):
        with pytest.raises(ValueError, match='gauge'):
            sm.one_electron(m, **kw)
    with pytest.raises(MemoryError, match='moving magnetic'):
        sm.one_electron(m, gauge='london', balance='rmb', max_memory=.4)
