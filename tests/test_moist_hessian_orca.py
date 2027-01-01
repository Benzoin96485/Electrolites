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


@pytest.mark.parametrize('name,energy,hessian,dipole', [
    ('nle', 2.9699e-6, 1.86092e-4, 3.87778e-4),
    ('nle-iswig', 1.72789e-5, 5.80404e-5, 5.29327e-4),
])
def test_nle_source_control(name, energy, hessian, dipole):
    """The two source choices have different physical predictions on this grid."""
    data = read()[name]
    potential = compare(CASES[name], data)
    mixed = compare(CASES[name], data, source='mixed')
    assert potential['response'] < 1.e-9 and mixed['response'] < 1.e-9
    assert potential['energy'] == pytest.approx(energy, abs=1.e-9)
    assert abs(mixed['energy']) < 2.e-9
    assert mixed['0.002']['gradient_derivative'] < 1.e-7
    key = 'full0.00125'
    error = potential[key]['extrapolated']
    assert error['hessian'] == pytest.approx(hessian, abs=1.e-7)
    assert error['dipole'] == pytest.approx(dipole, abs=1.e-7)
    correct = mixed[key]['extrapolated']
    assert correct['hessian'] < 1.e-7 and correct['dipole'] < 2.e-7
    assert correct['frequency'] < .001 and correct['ir'] < .001


def test_reference_records(tmp_path):
    cases = read()
    assert set(cases) == set(CASES)
    assert sum(len(c['engrad']) for c in cases.values()) == 98
    assert sum(len(c['numfreq']) for c in cases.values()) == 45
    raw = json.loads(DATA.read_text())
    path = tmp_path/'test.json'
    raw['cases']['dpcm']['numfreq'][1]['hessian'][2].pop()
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='NumFreq'):
        read(path)


@pytest.mark.parametrize('name', [
    'cpcm', 'cosmo', 'iefpcm', 'ssvpe', 'dpcm', 'slic', 'lpb', 'nh2',
    'ief-iswig', 'slic-point', 'dpcm-iswig',
])
def test_native_derivatives(name):
    out = compare(CASES[name], read()[name])
    assert abs(out['energy']) < 2.e-9 and out['gradient'] < 2.e-8
    assert out['response'] < 1.e-9
    direct = out['0.002']
    assert abs(direct['slope']) < 2.e-9 and abs(direct['curvature']) < 2.e-6
    assert direct['gradient_derivative'] < 1.e-7
    coarse, middle, fine = [out['full'+step] for step in ('0.005', '0.0025', '0.00125')]
    assert 3*middle['hessian'] < coarse['hessian']
    assert 3*fine['hessian'] < middle['hessian']
    error = fine['extrapolated']
    assert error['hessian'] < (4.e-7 if name == 'nh2' else 4.e-8)
    assert error['dipole'] < (2.e-6 if name == 'nh2' else 3.e-7)
    assert error['frequency'] < .001 and error['ir'] < .001


def test_pressure_switch():
    out = compare(CASES['mix'], read()['mix'], axis=6)
    scan = out['scan']
    assert scan['anchor'] == 302
    assert scan['0.0003125']['areas'][1] < scan['upper'] < scan['area']
    small = scan['0.00015625']
    assert min(small['areas']) > scan['upper']
    assert small['changes'] == [None, None] and small['maximum'] < 1.e-7
    assert out['full0.00125']['hessian'] > 1.e-5
    assert out['full0.00015625']['hessian'] < 2.e-7
    assert out['full0.00015625']['dipole'] < 1.e-6
