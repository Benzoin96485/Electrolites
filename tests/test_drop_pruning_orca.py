"""Native geometry, surface assignment, forces and cutoff controls."""
import json

import numpy as np
import pytest

from benchmarks.drop_pruning_orca import CASES, DATA, compare, read


def test_native_record_integrity(tmp_path):
    rows = read()
    assert rows.keys() == CASES.keys()
    assert sum(len(row['engrad']) for row in rows.values()) == 41
    assert sum(len(row['surface']) for row in rows.values()) == 9787
    for name, expected in [('drop', [255, 253, 248, 241, 222, 211]),
                           ('isodensity', [255, 253, 248, 240, 222, 211])]:
        assert [len(rows[f'{name}-{i}']['surface']) for i in range(6)] == expected
    for preset, explicit in [('fast', 'explicit-86'), ('veryfast', 'explicit-50'),
                             ('default', 'drop-2')]:
        a, b = rows[preset], rows[explicit]
        assert a['surface'] == b['surface']
        assert a['engrad'][0]['values'] == b['engrad'][0]['values']
    for name, data in rows.items():
        assert all(row['orbital'] < 3.e-10 for row in data['engrad'])
        if len(data['engrad']) > 1:
            assert all(row['same_grid'] == (name != 'dense-974') for row in data['engrad'][1:])
    invalid = json.loads(DATA.read_text())
    invalid['cases']['dense-974']['engrad'][1]['same_grid'] = True
    path = tmp_path/'altered.json'
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match='point assignment'):
        read(path)


def check_case(name, gpu=False):
    out = compare(name, read()[name], gpu=gpu)
    assert np.isfinite(list(out.values())[1:]).all()
    if name == 'mix':
        # The pressure conversion implied by native pV/V differs from
        # PySCF's constants. Verify both raw terms as well as the diagnosis.
        assert abs(out['energy']) < 1.e-9 and abs(out['medium']) < 1.e-9
        assert abs(out['pv']) < 3.e-10 and abs(out['gost']) < 5.e-10
        assert abs(out['volume']) < 1.e-7 and abs(out['cpcm']) < 1.e-10
        assert abs(out['medium']-out['pressure_scale_shift']) < 1.e-10
    else:
        assert abs(out['energy']) < 5.e-10
        assert abs(out['medium']) < 5.e-10
    assert out['gradient'] < 3.e-9
    assert out['distance'] < 5.e-9
    assert out['area'] < 3.e-9
    assert out['switch_fun'] < 2.e-9
    assert out['charge_exp'] < 2.e-8
    if name in ('fine-974', 'dense-974'):
        assert out['active'] == 32
    if name == 'dense-974':
        assert not out['same_grid'] and 'direction' not in out
    elif CASES[name].stencil:
        assert out['same_grid'] and abs(out['direction']) < 1.e-8


@pytest.mark.parametrize('name', ['drop-0', 'default', 'drop-5', 'isodensity-4', 'nh2',
                                  'fast', 'veryfast', 'mix', 'fine-974', 'slic'])
def test_native_energy_and_forces(name):
    check_case(name)
