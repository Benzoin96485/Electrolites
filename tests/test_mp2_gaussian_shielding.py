"""Finite magnetization at individual nuclei, off-site probes and heights."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from benchmarks.mp2_gaussian_shielding import ORIGIN, POINT, check, mp2_shielding, ri, rot, system


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'ss'])
@pytest.mark.parametrize('label,frozen', [('water', 1), ('cart', 0), ('peroxide', 2)])
@pytest.mark.parametrize('gauge', ['common', 'giao'])
@pytest.mark.parametrize('target', ['atom', 'point', 'spin'])
def test_real_space_moments(model, label, frozen, gauge, target):
    r = check(model, label, frozen, gauge, target=target)
    assert r['scf'] < 1.e-5
    assert r['corr'] < 1.e-7


@pytest.mark.parametrize('origin', ['giao', 'site', 'nuclear', 'charge', ORIGIN])
def test_charge_and_order(origin):
    m = system('water')
    m.set_nuc_mod(0, 40.)
    m.set_nuc_mod(2, 3.)
    mf = ri.solve(m, method='jk')
    atoms = [2, 1, 0, 2]
    kw = dict(frozen=1, auxbasis=ri.PAIR, origin=origin)
    a = mp2_shielding.kernel(mf, atoms, magnetization='charge', **kw)
    b = mp2_shielding.kernel(mf, atoms, magnetization={0: 40., 2: 3.}, **kw)
    c = mp2_shielding.kernel(mf, points=a['coords'], magnetization={0: 3., 2: 40., 3: 3.}, **kw)
    for x in (a, b, c):
        assert_allclose(x['magnetization_exponents'], [3., 0., 40., 3.])
        for k in ('total', 'scf', 'corr', 'dia', 'para', 'scf_dia', 'corr_dia', 'isotropic'):
            assert_allclose(x[k], a[k], atol=1.e-10, rtol=0.)
            assert_allclose(x[k][0], x[k][3], atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('gauge', ['common', 'london'])
def test_spin_and_frame(gauge):
    m = system('peroxide')
    mf = ri.solve(m, method='j')
    q = Rotation.from_rotvec([.31, -.61, .74]).as_matrix()
    q[1] *= -1
    n = m.set_geom_(m.atom_coords() @ q+ORIGIN, unit='Bohr', inplace=False)
    other = ri.solve(n, method='j')
    kw = dict(frozen=2, auxbasis=ri.PAIR, c_os=1.3, c_ss=0., atoms=[2, 0, 1],
              magnetization={0: 3., 1: 2.5})
    x = rot.spin_rotation(mf, gauge=gauge, **kw)
    y = rot.spin_rotation(other, gauge=gauge, **kw)
    point = rot.spin_rotation(mf, gauge=gauge, **dict(kw, magnetization='point'))
    assert_allclose(x['magnetization_exponents'], [0., 3., 2.5])
    for key in ('total', 'electronic', 'shielding', 'shielding_dia', 'electronic_corr'):
        assert_allclose(q.T @ x[key] @ q, y[key], atol=5.e-7, rtol=0.)
        assert_allclose(x[key][0], point[key][0], atol=1.e-8, rtol=0.)
    assert_allclose(x['nuclear'], point['nuclear'], atol=1.e-11, rtol=0.)
    assert np.max(abs(x['electronic']-point['electronic'])) > .01
    site = mp2_shielding.kernel(mf, origin='site', **kw)
    shield = mp2_shielding.kernel(mf, origin='giao', **kw) if gauge == 'london' else site
    assert_allclose(x['shielding'], shield['total'].swapaxes(1, 2), atol=1.e-9, rtol=0.)
    assert_allclose(x['shielding_dia'], site['dia'].swapaxes(1, 2), atol=1.e-9, rtol=0.)


def test_nics_and_ambient_width():
    m = system('water')
    mf = ri.solve(m, method='exact')
    ring = [0, 1, 2]
    h = [.0, .5, .8, 1.]
    x = mp2_shielding.nics(mf, ring, h, magnetization={0: 1.25, 3: 2.})
    assert_allclose(x['magnetization_exponents'], [1.25, 0., 0., 2.])
    point = mp2_shielding.nics(mf, ring, h)
    with m.with_rinv_zeta(.4), m.with_rinv_origin(POINT), m.with_common_orig(ORIGIN):
        state = m._env.copy()
        y = mp2_shielding.kernel(mf, points=x['coords'], magnetization={0: 1.25, 3: 2.})
        assert_allclose(x['tensor'], -y['total'], atol=1.e-10, rtol=0.)
        limit = mp2_shielding.nics(mf, ring, h, magnetization=1.e15)
        assert_allclose(limit['tensor'], point['tensor'], atol=1.e-9, rtol=0.)
        assert_allclose(x['tensor'][1:3], point['tensor'][1:3], atol=1.e-10, rtol=0.)
        assert np.max(abs(x['tensor'][0]-point['tensor'][0])) > .01
        assert np.array_equal(m._env, state)


def test_invalid_probes():
    mf = ri.solve(system('water'), method='exact')
    for invalid in ('charge', {0: 'charge'}, {1: .5}, {False: 1.}, 0., np.inf):
        with pytest.raises(ValueError):
            mp2_shielding.kernel(mf, points=POINT, magnetization=invalid)
    for invalid in ({3: .5}, 'other', False, [2.], {0: 0.}, {1: np.nan}):
        for fn in (mp2_shielding.kernel, rot.spin_rotation):
            with pytest.raises(ValueError):
                fn(mf, magnetization=invalid)
