"""Full and modified velocity tensors under explicit fitted interactions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.polar_ri_odd import CASES, check, modes, mp, spectral, system


@pytest.mark.parametrize('xc,spin', CASES)
@pytest.mark.parametrize('only', [False, True])
def test_dense_modes(only, xc, spin):
    row = check(only, xc, spin)
    for key in ('velocity_static', 'velocity', 'modified_velocity', 'length_velocity',
                'dipole_dipole', 'residual'):
        assert row[key] < 5.e-8


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc,spin', [(None, 1), ('camb3lyp', 0)])
def test_default_and_dedicated_routes(only, xc, spin):
    mf = system(only, xc, spin)
    data = modes(mf)
    a = mp.polarizability(mf)
    assert_allclose(a['velocity'], spectral(data, 0.)['velocity_static'], atol=1.e-8, rtol=0.)
    for z in (0., -1.e-9, .2j):
        result = mp.velocity_polarizability(mf, z, origin=[-.4, .7, 1.])
        expected = spectral(data, z)
        for key in ('velocity_static', 'velocity', 'modified_velocity', 'length_velocity'):
            assert_allclose(result[key], expected[key], atol=5.e-8, rtol=0.)
        assert np.isfinite(result['sum_rule_error'])
