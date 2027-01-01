"""Dirac-Coulomb indirect nuclear interactions in a common fixed basis."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from benchmarks import spinor_ssc as ref
from electrolites import nuclear_isotopes as ni, spinor_ssc as ssc
from electrolites import x2c_spinor as sp


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'H2'])
@pytest.mark.parametrize('width', ['point', 4.7])
@pytest.mark.parametrize('negative', [False, True])
def test_independent(label, width, negative):
    v = ref.check(label, negative=negative, exponent=width)
    assert v['rpa'] < 2.e-12
    assert v['density'] < 2.e-10
    assert v['reciprocity'] < 1.e-14
    if negative:
        assert v['finite'] < 2.e-9


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'H2'])
def test_rkb_limit(label):
    v = ref.limit(label)
    err = np.asarray(v['error'])
    assert np.all(err[1:] < .28*err[:-1])
    if label == 'H2':
        assert_allclose(v['rhf'], [359.878818], atol=3.e-5)
        assert_allclose(v['projected'], [335.361816], atol=3.e-5)
        assert abs(v['projected_dso'][0]-v['dso'][0]) > 24.


@pytest.fixture(scope='module')
def water():
    return ref._state('water', False, 12.)


def test_order_and_reuse(water):
    m = water.mol
    sites = ni.select(m, {'O': 17, 1: 2})
    r = water.magnetic_response(atoms=[2, 0, 1], density=True, origin=[.3, -.7, .2])
    p = [(1, 0), (0, 1), (2, 1)]
    x = ssc.from_response(r, p, masses=sites)
    y = water.spin_spin(p, masses=sites)
    assert x.magnetic is r
    assert x.pairs == tuple(p)
    assert x.isotopes == sites
    assert x.reciprocity_error < 1.e-14
    for v in ('energy_derivative', 'J', 'K'):
        a = getattr(x, v)
        assert_allclose(a[0], a[1].T, atol=1.e-12)
        assert np.linalg.norm(a[0]-a[0].T) > 1.e-10
        assert_allclose(a, getattr(y, v), atol=1.e-10, rtol=1.e-10)
    for (i, j), hz in x.couplings().items():
        k = x.K_iso[x.pairs.index((i, j))]
        expected = k*1.e19*nist.NUC_MAGNETON**2*sites[i].g_N*sites[j].g_N/nist.PLANCK
        assert_allclose(hz, expected, rtol=1.e-13)
    z = water.spin_spin([(1, 2)], masses=sites)
    assert z.magnetic.atoms == (1, 2)
    assert_allclose(z.J[0], x.J[2].T, atol=1.e-9, rtol=1.e-10)


def test_isotope_rescaling(water):
    x = ssc.kernel(water)
    y = x.with_isotopes({'H': 2, 1: 1, 0: 16})
    assert y.magnetic is x.magnetic and y.K is x.K
    assert y.isotopes[0].A == 16 and y.isotopes[2].I == 1.
    assert_allclose(y.J[:2], 0.)
    assert np.max(abs(y.K[:2])) > 1.e-6
    assert_allclose(y.J[2], x.J[2]*ni.lookup('H', 2).g_N/ni.lookup('H', 1).g_N)
    z = y.with_isotopes({0: 17})
    assert z.isotopes[2] == y.isotopes[2]
    assert_allclose(z.J[0], x.J[0])
    assert z.isotopes[0].g_N < 0


def test_rotation(water):
    m = water.mol
    r = Rotation.from_rotvec((.09, -.81, .19)).as_matrix()
    m = m.set_geom_(m.atom_coords()@r+(.5, -.4, .6), unit='Bohr', inplace=False)
    other = sp.solve(m, light_speed=12., conv_tol=1.e-13, conv_tol_grad=1.e-10)
    x, y = [z.spin_spin(magnetization=4.7) for z in (water, other)]
    assert_allclose(x.J_iso, y.J_iso, atol=3.e-4, rtol=2.e-9)
    assert_allclose(r.T@x.energy_derivative@r, y.energy_derivative, atol=5.e-12)


@pytest.mark.parametrize('pairs', [[], [(0, 0)], [(1, True)], [(1, 1.3)], [(0, 1), (0, 1)],
                                   [(-1, 1)], [(1, 3)]])
def test_pairs(water, pairs):
    with pytest.raises(ValueError):
        water.spin_spin(pairs)


def test_guards(water):
    with pytest.raises(TypeError):
        ssc.kernel(water.mol)
    with pytest.raises(TypeError):
        ssc.from_response(water)
    for a in (water.magnetic_response(.01), water.magnetic_response([0.]),
              water.magnetic_response(damping=.01)):
        with pytest.raises(ValueError, match='static'):
            ssc.from_response(a)
    r = water.magnetic_response(atoms=[2, 1])
    with pytest.raises(ValueError, match='distinct'):
        ssc.from_response(r, [(0, 1)])
    with pytest.raises(ValueError, match='unrequested'):
        ssc.from_response(r, masses={'F': 19})
    with pytest.raises(ValueError, match='match'):
        ssc.from_response(r, masses={2: ni.lookup('N', 15)})
    with pytest.raises(TypeError):
        ssc.from_response(r, masses=[2, 1])
    a = r.response.alpha.copy()
    a[3, 6] += 1.e-6
    with pytest.raises(ArithmeticError, match='orders'):
        ssc.from_response(replace(r, response=replace(r.response, alpha=a)))
