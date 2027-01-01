"""Archive-only checks and optional original EEQ parameter comparisons."""
import json
import os

import numpy as np
import pytest

from benchmarks.draco_electric_orca import (
    CASES, DATA, REGULAR, compare, mixed_estimate, read,
)
from electrolites import draco_data


def test_reference_integrity(tmp_path):
    data = read()
    assert set(CASES) == set(data)
    assert sum(len(case['rows']) for case in data.values()) == 366
    assert sum(len(case[k]['rows']) for case in data.values()
               for k in ('mixed', 'regular') if k in case) == 432
    samples = [row for case in data.values() for row in case['numfreq']]
    assert len(samples) == 24 and sum(row['translated'] for row in samples) == 12
    assert sum(row['count'] for row in samples) == 432
    bad = json.loads(DATA.read_text())
    bad['cases']['cpcm-water-water']['regular']['rows'][0][0] = 0.
    path = tmp_path/'corrupt.json'
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='displaced field series'):
        read(path)


def test_mixed_order():
    """Signed asymmetric matrix and independent errors of both step sizes."""
    mixed = read()['cpcm-water-water']['regular']
    exact = np.arange(9.).reshape(3, 3)-2.
    for row in mixed['rows']:
        t, field = row[0], np.array(row[1:4])
        row[4:7] = (t*exact @ field + t**3*field + t*field**3 + t**2*field**2).tolist()
    np.testing.assert_allclose(mixed_estimate(mixed), exact, atol=1.e-13, rtol=0.)


@pytest.mark.parametrize('name', list(CASES))
def test_orca(name):
    path = draco_data.archive_path()
    if not path.is_file() and not os.getenv('ELECTROLITES_DRACO_DATA'):
        pytest.skip('optional DRACO v1.0.0 data')
    data = read()[name]
    report = compare(name, data)
    assert report['points'] == 0 and report['radii'] < 3.e-8
    assert report['energy'] < 3.e-9 and report['center_gradient'] < 2.e-8
    assert report['center_dipole'] < 1.e-7
    if CASES[name]['charge']:
        assert report['origin_shift'] > .05
    assert report['beta_check'] < 1.e-7 and report['translation'] < 1.e-7
    assert report['field_residual'] < 1.e-8 and report['second_residual'] < 1.e-8
    assert report['radius'] > .03 and report['activity_radius'] > 1.
    diff = report['extrap2']
    assert diff['polarizability'] < 5.e-6 and diff['energy_alpha'] < 4.e-6
    assert diff['beta'] < .002 and diff['energy_beta'] < .001
    assert diff['apt'] < 1.e-5 and diff['derivative'] < .006
    assert diff['frozen'] > .03
    assert diff['full']['activity'] < .2 and diff['full']['depolarization'] < .001
    if name in REGULAR:
        assert report['mixed']['changed'] > 0
    control = report.get('regular', report['mixed'])
    assert control['changed'] == control['mismatched'] == 0
    assert control['points'] == [data['points']]
    assert control['derivative'] < 2.e-4
    assert control['derivative'] < .005*control['fixed_radii']
