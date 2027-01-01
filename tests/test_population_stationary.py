"""SCF threshold controls independent of the device population code."""
import json

import numpy as np
import pytest

from benchmarks.population_stationary import CASES, DATA, independent, inputs


@pytest.mark.parametrize('key', CASES)
def test_stationary_matrix_products(key):
    rows = json.loads(DATA.read_text())
    assert {k: v['input'] for k, v in rows.items()} == dict(inputs())
    solution = independent(key)
    shift = independent(key, .25) if key == 'fecl4' else None
    for name in ('mulliken_charge', 'mulliken_spin', 'lowdin_charge', 'lowdin_spin'):
        if shift:
            np.testing.assert_allclose(shift[name], solution[name], atol=1.e-8, rtol=0)
        very = rows[key+'-v']
        tol = 1.e-5 if name.endswith('spin') else 2.e-6
        np.testing.assert_allclose(very[name], solution[name], atol=tol, rtol=0)
        for mode in ('x', 'q'):
            ref = rows[key+'-'+mode]
            assert abs(ref['energy']-solution['energy']) < 3.e-9
            assert ref['gradient'] < 1.e-8
            np.testing.assert_allclose(ref[name], solution[name], atol=5.e-8, rtol=0)
    if key == 'fecl4':
        charge = solution['mulliken_charge'][0]
        # The interval verified here isolates a rounding effect in the old test.
        printed = round(very['mulliken_charge'][0], 6)
        assert abs(very['mulliken_charge'][0]-charge) < 2.e-6 < abs(printed-charge)
        assert very['gradient'] > 2.e-6
