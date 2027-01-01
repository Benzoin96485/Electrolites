"""Four-component Sternheim expectation value and nonrelativistic limit."""
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from scipy.spatial.transform import Rotation

from benchmarks import spinor_sternheim as ref
from electrolites import nmr, spinor_ssc as ssc, x2c_spinor as sp


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'H2'])
@pytest.mark.parametrize('width', ['point', 2.3, 200.])
def test_real_space(label, width):
    v = ref.check(label, exponent=width, level=6)
    large, small = v['errors']
    assert large < 9.e-7 and small < 8.e-8
    assert min(v['maxima']) > 1.e-4


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'H2'])
def test_ramsey_limit(label):
    v = ref.limit(label)
    e = np.array(v['errors'])
    assert np.all(e[1:] < .28*e[:-1])
    assert e[-1, 1] < 3.e-4 and e[-1, 0] < .03


@pytest.mark.parametrize('metal', ['C', 'Si'])
@pytest.mark.parametrize('tight', [0, 3])
def test_published_diamagnetic(metal, tight):
    v = ref.table_iv(metal, tight=tight)
    assert_allclose(v['mixed_derivative'], v['table_iv'], atol=.005, rtol=0.)
    assert np.all(abs(np.subtract(v['half'], v['table_iv'])) > .005)
    path = Path(ref.__file__).parent/'data'/'spinor_sternheim_orca7.json'
    archive = json.loads(path.read_text())
    assert sorted(archive) == sorted(row[0] for row in ref.native_cases())
    for name, m, t, grid, _ in ref.native_cases():
        if (m, t) != (metal, tight):
            continue
        native = archive[name]
        assert native['version'] == '7.0.0'
        assert (native['metal'], native['tight'], native['grid']) == (m, t, grid)
        assert abs(native['energy']-v['energy']) < 1.e-9
        values = np.repeat(v['mixed_derivative'], [4, 6])
        assert_allclose(native['J'], values, atol=2.e-6 if grid == 7 else 4.e-5, rtol=0.)


@pytest.fixture(scope='module')
def water():
    return ref._state('water', False, 12.)


@pytest.mark.parametrize('width', ['point', 2.3, 200.])
def test_both_orders_and_isotopes(water, width):
    pairs = [(1, 0), (0, 1), (2, 1)]
    x = ssc.sternheim(water, iter(pairs), magnetization=width, density=True)
    y = ssc.from_response(x.magnetic, pairs)
    assert y.diamagnetic is None and y.J_diamagnetic is None
    assert x.magnetic.response.rkb_density is not None
    assert not x.magnetic.response.negative
    assert x.pairs == x.diamagnetic.pairs == tuple(pairs)
    assert_allclose(y.J+x.J_diamagnetic, x.J, atol=2.e-8, rtol=1.e-13)
    assert_allclose(x.J[0], x.J[1].T, atol=1.e-8)
    assert_allclose(x.diamagnetic.small[0], x.diamagnetic.small[1].T)
    assert np.max(abs(x.J_diamagnetic[0]-x.J_diamagnetic[0].T)) > 1.
    z = x.with_isotopes({1: 2})
    assert z.diamagnetic is x.diamagnetic
    assert z.K is x.K
    ratio = z.isotopes[1].g_N/x.isotopes[1].g_N
    assert_allclose(z.J_diamagnetic, x.J_diamagnetic*ratio)


def test_gaussian_charge_mixed_and_rotation():
    m = gto.M(atom='He .1 -.2 .3; H .43 .08 .91', basis='6-31g**',
              nucmod={'He': 'gauss'}, charge=1, verbose=0)
    rot = Rotation.from_rotvec([.43, -.23, .18]).as_matrix()
    other = m.set_geom_(m.atom_coords() @ rot.T+np.array([2., .4, .9]),
                        unit='bohr', inplace=False)

    def calc(mol):
        state = sp.solve(mol, light_speed=12., conv_tol=1.e-13, conv_tol_grad=1.e-10)
        d = ssc.diamagnetic(state, [(1, 0)])
        assert mol._env[mol._atm[0, gto.PTR_ZETA]] > 0.
        return np.vstack((d.large, d.small))*12.**4

    assert_allclose(calc(other), rot @ calc(m) @ rot.T, atol=1.e-10, rtol=1.e-9)


@pytest.mark.parametrize('zetas', [(0., 0.), (3.2, 0.), (1.4, 3.2), (0., 1.e9), (1.e3, 5.e3)])
def test_ao_orders(water, zetas):
    m = water.mol
    a, b = m.atom_coords()[:2]
    x = nmr.dso_integral(m, a, b, 48, zetas=zetas)
    y = nmr.dso_integral(m, b, a, 97, zetas=zetas[::-1])
    assert_allclose(x, y.swapaxes(0, 1), atol=2.e-11, rtol=0.)
    assert_allclose(x, x.swapaxes(-1, -2), atol=1.e-13, rtol=0.)


def test_validation(water):
    with pytest.raises(TypeError):
        ssc.sternheim(water.mol)
    with pytest.raises(ValueError):
        ssc.diamagnetic(water, [(0, 0)])
    with pytest.raises(ValueError):
        ssc.diamagnetic(water, magnetization=-2.)
    for n in (0, -1, True, 6.1):
        with pytest.raises(ValueError):
            ssc.sternheim(water, nquad=n)
    a, b = water.mol.atom_coords()[:2]
    for z in ((-1., 2.), (np.inf, 0.), (0., np.nan)):
        with pytest.raises(ValueError):
            nmr.dso_integral(water.mol, a, b, zetas=z)
