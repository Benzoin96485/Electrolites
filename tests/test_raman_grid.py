"""Direct and RI-JK KS quadrature motion in the Raman modes."""
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks import raman_rij as bench
from electrolites import _vcd, vibrations as vib


@pytest.mark.parametrize('name', ['pbe0', 'cam', 'pbe', 'tpssh'])
@pytest.mark.parametrize('only', [None, False])
def test_moving_and_frozen_quadrature(name, only):
    row = bench.check(name, only=only, diagnostic=True)
    assert row['motion'] > 1.e-3
    assert row['alpha_motion'] > 1.e-3
    # RI-JK CAM-B3LYP has a small shared offset on both grids. Isolate
    # the actual correction as well as comparing each full contraction.
    assert row['motion_error'] < 1.e-8
    assert max(row['hessian'], row['fixed_grid']) < 1.e-7
    assert row['energy'] < 2.e-6
    assert row['alpha'] < 1.e-5


@pytest.mark.parametrize('name,only', [('pbe0', None), ('cam', None),
                                       ('pbe', False), ('tpssh', False)])
def test_same_grid_in_native_hessian_and_field(name, only):
    mf = bench.solve(name, only=only)
    coords, weights = mf.grids.coords.copy(), mf.grids.weights.copy()
    h = _vcd.nuclear_hessian(mf)
    ref = vib.raman(mf, hessian=h, extrapolate=False)
    result = vib.raman(mf, extrapolate=False)
    for key in ('frequency', 'derivative', 'activity', 'depolarization'):
        assert_allclose(result[key], ref[key], atol=1.e-7, rtol=1.e-8)
    assert_array_equal(mf.grids.coords, coords)
    assert_array_equal(mf.grids.weights, weights)
