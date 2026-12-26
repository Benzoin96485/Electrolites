"""Replay Skala numerical frequency requests and ORCA Cartesian response tables."""
import json
from pathlib import Path

import numpy as np

from benchmarks.skala_orca_hessian import (
    CAPTURE, PROFILES, SYSTEMS, WARNING, deck, inputs, replay, slopes,
)


def test_orca_frequency_controls():
    path = Path(__file__).parents[1]/'benchmarks/data/skala_hessian_orca7.json'
    data = json.loads(path.read_text())
    cases = data['cases']
    assert data['orca'] == '7.0.0' and data['weight_cut'] == 0.
    assert cases.keys() == {f'{p}-{s}' for p in PROFILES for s in SYSTEMS}
    for name in SYSTEMS:
        for profile, (level, step) in PROFILES.items():
            row = cases[f'{profile}-{name}']
            assert row['input'] == deck(profile, name)
            assert row['fallback'] == (WARNING if profile == 'Freq' else None)
            assert row['step'] == step and row['displacements'] == 12
            assert f'DefGrid{level}' in row['input']
            assert all(freq == 0. for freq in row['frequency'][:6])
            mol, h, _ = inputs(row)
            assert mol.spin == SYSTEMS[name][0]-1
            np.testing.assert_allclose(h.reshape(3, 3, 3, 3).sum(0), 0., atol=1.e-8)
            np.testing.assert_allclose(np.array(row['apt']).reshape(3, 3, 3).sum(0),
                                       0., atol=1.e-8)
            frequency, intensity = replay(row)
            np.testing.assert_allclose(frequency, 0., atol=3.e-4)
            np.testing.assert_allclose(intensity, 0., atol=5.e-6)
        freq, small, fine = [cases[f'{p}-{name}'] for p in ('Freq', 'NumFreq2', 'NumFreq3')]
        assert freq['ngrid'] == small['ngrid'] < fine['ngrid']
        assert abs(freq['energy']-small['energy']) < 1.e-7
        assert np.max(abs(np.subtract(freq['frequency'], small['frequency']))) > .1
        assert np.max(abs(np.subtract(small['frequency'], fine['frequency']))) > .1


def test_orca_displaced_scf():
    path = Path(__file__).parents[1]/'benchmarks/data/skala_hessian_orca7.json'
    cases = json.loads(path.read_text())['cases']
    for name in SYSTEMS:
        for profile in ('NumFreq2', 'NumFreq3', 'All2'):
            row = cases[f'{profile}-{name}']
            _, h, _ = inputs(row)
            for sign, outside in zip((-1, 1), row['outside']):
                assert outside['input'] == deck(profile, name, sign*row['step'])
                assert outside['guess'] == 'MODEL POTENTIAL'
            hxx, apt = slopes(row['outside'])
            if profile not in CAPTURE:
                assert abs(apt[0]-row['apt'][3][0]) > .005
                continue
            for inner, outer in zip(row['inside'], row['outside']):
                assert inner['mode'] == outer['mode']
                assert inner['guess'] == 'MOREAD'
                np.testing.assert_allclose(inner['xyz_bohr'], outer['xyz_bohr'], atol=2.e-11, rtol=0)
                assert abs(inner['energy']-outer['energy']) < 1.e-7
            hh, aa = slopes(row['inside'])
            np.testing.assert_allclose(hh, h[3, 3], atol=5.e-10, rtol=0)
            np.testing.assert_allclose(aa, row['apt'][3], atol=5.e-10, rtol=0)
            negative = row['inside'][0]
            if profile == 'NumFreq2':
                assert negative['cycles'] == 3 and negative['mode'] == 'Total+1el-Energy'
                assert negative['max_dp'][0] > 300*negative['max_dp'][1]
                assert abs(hh-hxx) > .0004
                assert abs(aa[0]-apt[0]) > .014
            else:
                assert negative['cycles'] > 3 and negative['mode'] == 'All-Criteria'
                assert max(x['max_dp'][0] for x in row['inside']) < 3.e-8
                assert abs(hh-hxx) < 4.e-6 and abs(aa[0]-apt[0]) < 3.e-5
                np.testing.assert_allclose(aa, apt, rtol=0, atol=6.e-5)
