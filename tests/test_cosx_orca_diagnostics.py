"""Recompute derivative diagnostics from the small ORCA 7.0.0 output archive."""
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / 'benchmarks' / 'data'


def test_archived_orca_derivatives():
    archive = json.loads((DATA / 'cosx_orca7_derivatives.json').read_text())
    ref = json.loads((DATA / 'cosx_orca7.json').read_text())
    baseline = {(r['mol'], r['method'], r['ri']): r for r in ref['runs']
                if r['basis'].lower() == 'def2-svp'}
    assert len(archive) == 20
    assert sum(len(r['values']) for r in archive) == 124
    for row in archive:
        name, method, ri = row['mol'], row['method'], row['ri']
        values = {float(k): v for k, v in row['values'].items()}
        if row['mode'] == 'default':
            old = baseline[name, method, ri]
            assert values[0]['e'] == old['e']
            assert values[0]['g'] == old['grad']
        steps = sorted((h for h in values if h > 0), reverse=True)
        assert set(values) == {0., *steps, *(-h for h in steps)}
        slopes = [(values[h]['e'] - values[-h]['e']) / (2 * h) for h in steps]
        errors = [(x - values[0]['g'][2]) * 1e6 for x in slopes]
        np.testing.assert_allclose(row['slopes'], slopes, rtol=0., atol=1e-14)
        np.testing.assert_allclose(row['error_uEh_per_bohr'], errors,
                                   rtol=0., atol=1e-8)
        for point in values.values():
            assert point['legacy'] == ('RIJCOSX' in ri)
            assert len(point['g']) == len(ref['geometry'][name][2].split(';')) * 3


def test_final_grid_changes_energy_slopes_but_leaves_mp2_gradients_identical():
    archive = json.loads((DATA / 'cosx_orca7_derivatives.json').read_text())
    checked = 0
    for name in ('h2o', 'nh2', 'h2co'):
        values = {row['mode']: row['values'] for row in archive
                  if row['mol'] == name and row['method'] == 'RI-MP2'
                  and row['ri'] == 'RIJCOSX DEFGRID2'}
        a, b = values['default'], values['no-final']
        diff = {}
        for h in a:
            assert a[h]['final'] and not b[h]['final']
            assert a[h]['grids'] == b[h]['grids']
            assert a[h]['g'] == b[h]['g']
            checked += len(a[h]['g'])
            diff[float(h)] = a[h]['e'] - b[h]['e']
        slopes = np.array([(diff[h] - diff[-h]) / (2 * h)
                           for h in (5e-4, 2.5e-4, 1.25e-4)])
        assert np.min(abs(slopes)) > 4e-5
        assert np.ptp(slopes) < .02 * abs(np.mean(slopes))
    assert checked == 270
