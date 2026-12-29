"""Check the retained numerics and the ORCA status/GBW diagnostics offline."""
import json

import numpy as np
from numpy.testing import assert_allclose

from benchmarks import local_eom_pair_dyson as local, local_eom_pair_dyson_orca as control


def test_lambda_archive():
    data = json.loads(local.DATA.read_text())
    assert data['atom'] == local.ATOM and data['aux'] == local.AUX
    for name, row in data['cases'].items():
        n, v = row['nocc'], row['nvir']
        assert row['full_size'] == n*v+n*v*(n*v+1)//2
        assert row['direct_error'] < 1e-9
        steps = row['steps']
        assert all(x['projected'] < 1e-9 for x in steps)
        assert all(a['size'] < b['size'] and a['full'] > b['full']
                   for a, b in zip(steps, steps[1:]))
        assert row['converged'] == (steps[-1]['full'] < 1e-8) == (name != 'dimer')
        for sec in ('IP', 'EA'):
            results = row[sec]['steps']
            assert len(results) == len(steps)
            for result in results:
                diff = np.array(result['residue'])-row[sec]['exact_residue']
                assert_allclose(np.max(abs(diff)), result['residue_error'],
                                atol=2e-11, rtol=1e-5)
                assert result['charged_mo_error'] < 1e-10
            if row['converged']:
                assert results[-1]['ground_mo_error'] < 1e-9
    assert data['cases']['water']['t_singles_residual'] > .001


def test_external_controls():
    data = json.loads(control.DATA.read_text())
    assert data['water'] == local.ATOM and data['hf'] == control.HF
    assert data['version'] == '7.0.0' and data['max_reader_delta'] < 1e-10
    cases = data['cases']
    assert set(cases) == set(dict(control._inputs()))
    for key, row in cases.items():
        # Zero exit status even on the confirmed BLAS failures.
        assert row['exit_code'] == 0
        failure = key == 'IP_local_frozen' or key.endswith('_frozen_on')
        assert (row['status'] == 'BLAS-ERROR') == failure
        assert row['exports'] == (0 if failure or key.endswith('_off') else 3)
        if key.endswith('_on'):
            assert row['energy'] == cases[key[:-2]+'off']['energy']
        if key[:2] not in ('IP', 'EA') or failure:
            continue
        assert row['max_other_delta'] < 1e-9
        if key == 'IP_local_all':
            assert row['lmoframe_max_delta'] < 1e-9
            assert row['difference']['charged'][0] < 1e-4
            trial = row['occupied_reinterpreted']
        else:
            axis = 'x' if key.startswith('IP') else 'y'
            assert abs(row['raw'][axis][1]) < .35
            assert row['raw']['charged'][1] < .6
            trial = row['difference']
        assert_allclose(abs(np.array([trial['x'], trial['y']])), 1., atol=2e-6, rtol=0.)
        for side in ('charged', 'ground'):
            assert min(trial[side]) > .996
