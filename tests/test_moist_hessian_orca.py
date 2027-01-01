"""Archived ORCA 7 gradients, Hessians and spectra. No ORCA executable needed."""
import json

import pytest

from benchmarks.moist_hessian_orca import CASES, DATA, compare, read


def test_input_guards(tmp_path):
    raw = json.loads(DATA.read_text())
    raw['cases']['nle']['engrad'][1]['offset'] = 0
    path = tmp_path/'test.json'
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='stencil'):
        read(path)


def test_nle_source_control():
    """The two source choices have different physical predictions on this grid."""
    data = read()['nle']
    potential = compare(CASES['nle'], data)
    mixed = compare(CASES['nle'], data, source='mixed')
    assert potential['response'] < 1.e-9 and mixed['response'] < 1.e-9
    assert potential['energy'] == pytest.approx(2.9699e-6, abs=1.e-9)
    assert abs(mixed['energy']) < 2.e-9
    assert mixed['0.002']['gradient_derivative'] < 1.e-7
    key = 'full0.00125'
    error = potential[key]['extrapolated']
    assert error['hessian'] == pytest.approx(1.86092e-4, abs=1.e-7)
    assert error['dipole'] == pytest.approx(3.87778e-4, abs=1.e-7)
    correct = mixed[key]['extrapolated']
    assert correct['hessian'] < 1.e-7 and correct['dipole'] < 2.e-7
    assert correct['frequency'] < .001 and correct['ir'] < .001
