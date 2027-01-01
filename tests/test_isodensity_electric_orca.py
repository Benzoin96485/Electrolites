"""Offline ORCA 7.0.0 field series and all-coordinate NumFreq controls."""
import json

import numpy as np
import pytest

from benchmarks.isodensity_electric_orca import CASES, DATA, compare, read


def test_field_and_frequency_inputs(tmp_path):
    data = read()
    assert set(data) == set(CASES)
    assert sum(len(d['rows']) for d in data.values()) == 793
    assert sum(len(d['numfreq']) for d in data.values()) == 23
    for key, d in data.items():
        row = np.array(d['rows'])
        assert np.all(row[:, -1] == (379 if key == 'nh2' else 382))
        assert max(row[:, -2]) < 3.e-10
    obj = json.loads(DATA.read_text())
    obj['cases']['gost']['rows'][1][0] = 0.
    path = tmp_path/'bad.json'
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='field series'):
        read(path)
    obj = json.loads(DATA.read_text())
    obj['cases']['mix']['numfreq'][-1]['mass'][0] += .1
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='NumFreq'):
        read(path)


@pytest.mark.parametrize('name', list(CASES))
def test_independent_field_differences(name):
    case = read()[name]
    out = compare(name, case)
    assert out['stencil_evaluations'] == 24 and not out['changes']
    assert out['field_residual'] < 1.e-8 and out['second_residual'] < 1.e-8
    assert out['beta_difference'] < 1.e-7 and out['permutation_error'] < 3.e-6
    assert out['translation'] < 2.e-7 and out['volume_response'] > 1.
    assert abs(out['energy']) < 3.e-9 and out['gradient'] < 1.e-8
    assert out['dipole'] < 5.e-8 and out['numfreq_apt'] < 4.e-6
    r = out['extrap2']
    radical = name == 'nh2'
    assert r['polarizability'] < (2.e-6 if radical else 2.e-7)
    assert r['energy_alpha'] < 2.e-6 and r['energy_beta'] < 5.e-4
    assert r['beta'] < (.0015 if radical else 8.e-5)
    assert r['apt'] < (7.e-7 if radical else 7.e-8)
    assert r['derivative'] < (3.e-4 if radical else 2.e-5)
    assert r['activity'] < .001 and r['depolarization'] < 6.e-6


def test_nle_source_control():
    # Only the explicit mixed-source convention tracks this ORCA input.
    out = compare('nle', read()['nle'], source='potential')
    r = out['extrap2']
    assert r['polarizability'] > .0004 and r['beta'] > .008 and r['derivative'] > .002


def test_pressure_window():
    """The analytic medium kernel remains valid at the central projection."""
    from benchmarks.isodensity_orca import _reference
    from electrolites import isodensity_electric

    mf = _reference('mix', False)
    with pytest.raises(ValueError, match='GOSTSHYP pressure switch'):
        isodensity_electric.raman_response(mf, step=.012, order=2)
