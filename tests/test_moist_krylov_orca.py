"""ORCA 7 GMRES, unscaled DPCM and dense/matrix-free boundary controls."""
import json

import numpy as np
import pytest

from benchmarks.moist_krylov_orca import CASES, DATA, MODES, compare, read


def test_archive(tmp_path):
    rows = read()
    assert rows.keys() == CASES.keys()
    assert sum(len(r['surface']) for r in rows.values()) == 7587
    for variant in ('ext', 'ext-tight'):
        assert sum(len(r) for d in rows.values() for r in d[variant].values()) == 114
        for cases in rows.values():
            dense = cases[variant]['dense']
            for mode in MODES:
                for left, right in zip(cases[variant][mode], dense):
                    assert left['points'] == right['points']
                    assert left['orbital'] < (3.e-10 if variant == 'ext-tight' else 7.e-9)
                    np.testing.assert_allclose(left['values'], right['values'], rtol=0.,
                                               atol=5.e-11 if variant == 'ext-tight' else 8.e-10)
    for cavity in ('drop', 'iswig', 'isodensity'):
        for mode in MODES:
            original = rows['original-'+cavity]['ext-tight'][mode]
            scaled = rows['dpcm-'+cavity]['ext-tight'][mode]
            for a, b in zip(original, scaled):
                np.testing.assert_allclose(a['values'], b['values'], rtol=0., atol=4.e-12)
    invalid = json.loads(DATA.read_text())
    invalid['cases']['original-drop']['ext-tight']['iterative'].pop()
    path = tmp_path/'invalid.json'
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match='incomplete solver stencil'):
        read(path)


@pytest.mark.parametrize('name', ['original-drop', 'dpcm-drop', 'slic-iswig', 'lpb-drop',
                                  'nle-drop', 'iefpcm-nh2', 'ssvpe-drop', 'cpcm-isodensity'])
def test_native_gradients(name):
    out = compare(name, read()[name], 'iterative')
    assert abs(out['energy']) < 5.e-10
    assert abs(out['medium']) < 5.e-10
    assert out['gradient'] < 3.e-9
    assert abs(out.get('direction', 0.)) < 2.e-9
    assert out['matched'] == min(out['points'], out['orca_points'])
    for channel in ('distance', 'missing_area', 'area', 'potential', 'weight'):
        assert out[channel] < 3.e-9
    if name.startswith(('cpcm', 'nle')):
        assert 'apparent' not in out
    else:
        assert out['apparent'] < 3.e-9
    assert out['solves'] > 0 and out['max_relative_residual'] <= 1.e-12
    if not name.startswith('cpcm'):
        assert out['transpose_solves'] > 0
