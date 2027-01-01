"""Displaced SCFs and rigid-motion checks for EDA dividing surfaces."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.eda_boundary_motion import check, solve, system
from electrolites import eda_boundary_motion as moving


@pytest.mark.parametrize('label', ['complex', 'ions', 'trimer', 'chain', 'polarized'])
@pytest.mark.parametrize('cp', [False, True])
def test_displaced(label, cp):
    errors, sliding = check(label, cp)
    assert max(errors.values()) < 2.e-7, errors
    assert sliding > 1.e-6


@pytest.mark.parametrize('cp', [False, True])
def test_moving_grid(cp):
    errors, sliding = check('complex', cp, xc='pbe')
    assert max(errors.values()) < 5.e-7, errors
    assert sliding > 1.e-4


def reference(label, cp):
    mol, fragments, kw = system(label)
    return solve(mol, fragments, cp, kw)


def test_reverse_multiple():
    mf, res = reference('chain', False)
    v = np.random.default_rng(79).normal(size=(2, 4, 3))
    f = moving.kernel(mf, res, range(2), v)
    b = moving.kernel(mf, res, [1, 0], v)
    assert len(f.distances) == 3
    assert_allclose(f.position, b.position[::-1], atol=1.e-10)
    assert_allclose(f.position_derivative, b.position_derivative[:, ::-1], atol=1.e-9)
    assert_allclose(f.density_derivative, b.density_derivative[:, ::-1], atol=1.e-9)
    assert_allclose(f.deformation.derivative.charge, -b.deformation.derivative.charge[:, ::-1],
                    atol=1.e-9)
    assert_allclose(f.deformation.derivative.density, b.deformation.derivative.density[:, ::-1],
                    atol=1.e-9)


def test_rigid_motion():
    mf, res = reference('complex', True)
    p = mf.mol.atom_coords()
    omega = np.array([.2, -.4, .9])
    v = np.array([p*0, p*0+.5, np.cross(omega, p)])
    a = moving.kernel(mf, res, [0, 1], v)
    assert_allclose(a.position_derivative[1], .5, atol=1.e-9)
    assert_allclose(a.position_derivative[2], np.cross(omega, a.position), atol=1.e-9)
    for x in (a.distance_derivative, a.density_derivative, a.deformation.derivative.charge,
              a.deformation.derivative.density, a.deformation.dipole):
        assert_allclose(x, 0., atol=1.e-8)


def test_linear_combination():
    mf, res = reference('ions', True)
    a = moving.kernel(mf, res, [0, 1])
    assert a.distance_derivative.shape == (6, 1)
    v = np.arange(6.)
    b = moving.kernel(mf, res, [0, 1], v.reshape(2, 3))
    assert_allclose(v @ a.distance_derivative, b.distance_derivative[0], atol=1.e-9)
    assert_allclose(v @ a.deformation.derivative.charge,
                    b.deformation.derivative.charge[0], atol=1.e-9)


def test_feature():
    import electrolites
    assert 'eda_boundary_motion' in electrolites.enable('eda_boundary_motion')
    assert electrolites.eda_boundary_motion.kernel is moving.kernel


def test_validation():
    mf, res = reference('complex', False)
    v = np.zeros((3, 3))
    for bad in (-1., True, np.nan, np.inf):
        with pytest.raises(ValueError, match='slope_min'):
            moving.kernel(mf, res, (0, 1), v, slope_min=bad)
    with pytest.raises(ValueError, match='different fragments'):
        moving.kernel(mf, res, (1, 2), v)
    with pytest.raises(ValueError, match='no resolved'):
        moving.kernel(mf, res, (0, 1), v, density_min=10.)
    with pytest.raises(ArithmeticError, match='ill-conditioned'):
        moving.kernel(mf, res, (0, 1), v, slope_min=10.)
    for key in ('mp2', 'dm_mp2_correction', 'solvent'):
        with pytest.raises(NotImplementedError, match='vacuum SCF'):
            moving.kernel(mf, dict(res, **{key: 0}), (0, 1), v)
    with pytest.raises(ValueError, match='original adduct'):
        moving.kernel(mf, dict(res, mol=mf.mol.copy()), (0, 1), v)
    for key in ('dm_adduct', 'dm_promolecule'):
        with pytest.raises(ValueError, match='density differs'):
            moving.kernel(mf, dict(res, **{key: res[key]+.1}), (0, 1), v)
