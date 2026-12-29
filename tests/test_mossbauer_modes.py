"""Timed fixed-state comparisons against independent full chloride responses."""
import json

import numpy as np
import pytest

from benchmarks import mossbauer_mirror as mirror, mossbauer_modes as modes


@pytest.mark.parametrize('backend,path', [('cpu', modes.DATA), ('gpu', modes.GPU_DATA)])
def test_solvated_chloride_modes(backend, path):
    reference = json.loads(mirror.DATA.read_text())
    measured = json.loads(path.read_text())
    assert set(measured) == {'-1', '1'}
    for sign in (-1, 1):
        case = measured[str(sign)]
        assert np.sign(case['V'][0][2]) == -sign
        assert case['order'] == (['full', 'projected'] if sign < 0 else ['projected', 'full'])
        expected = mirror.slopes(reference, sign, backend)
        for key in ('full', 'projected'):
            info = case['timing'][key]
            assert info['backend'] == backend
            assert info['rhs'] == ([12, 3] if key == 'full' else [1])
            assert 0 < info['products'] <= info['vectors']
            assert 0 < info['seconds'] < np.inf and info['residual'] < 1.e-8
            row = case['derivatives'][key]
            for k, field in (('V', 'dV'), ('dEQ_mm_s', 'd_dEQ_mm_s'), ('rho0', 'drho0')):
                np.testing.assert_allclose(row[field], expected[k], atol=1.e-9, rtol=0.)
        for err in modes.errors(case).values():
            assert err < 1.e-9
