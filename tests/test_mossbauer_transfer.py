"""Control training membership, matched predictions and extrapolation flags."""
from dataclasses import replace
import json

import numpy as np
import pytest

from benchmarks import mossbauer_transfer as transfer


@pytest.fixture(scope='module')
def inputs():
    with pytest.warns(UserWarning) as warnings:
        fits = transfer.standards()
    assert len(warnings) == 2
    water = json.loads(transfer.water.DATA.read_text())
    chloride = json.loads(transfer.chloride.DATA.read_text())
    return fits, water, chloride


@pytest.mark.parametrize('omit', [False, True])
def test_unseen_sites(inputs, omit):
    data = transfer.evaluate(*inputs, omit_feno6=omit)
    train, test = data['training'], data['targets']
    assert set(train) == {'fe2poroac', 'fe3az', 'fe3mac', 'fe3oeppy', 'fe3poro2',
                          'fe4mac', 'fe4poro', 'feno7'} | (set() if omit else {'feno6'})
    assert len(set(test)) == 8 and set(train).isdisjoint(test)
    assert len(data['results']) == 8
    for (m, b), source in inputs[0].items():
        item = data['results'][f'{m}-{b}']
        r = source.regression
        i = [r.names.index(k) for k in train]
        x, y = r.density[i], r.shift[i]
        target = np.array([r.shift[r.names.index(k)] for k in test])
        slope, intercept = np.linalg.lstsq(np.column_stack((x-x.mean(), np.ones(len(i)))), y,
                                           rcond=None)[0]
        assert item['density']['fe2cl4']['cpu'] == inputs[2][f'{m}-{b}']['cpu']['after']['rho0']
        p = item['predictions']
        assert set(p) == {'si', 'orca', 'cpu', 'gpu'}
        for backend, row in p.items():
            rho = np.array([item['density'][k][backend] for k in test])
            expected = slope*(rho-x.mean())+intercept
            np.testing.assert_allclose([row['shift'][k] for k in test], expected, atol=1.e-11, rtol=0.)
            errors = expected-target
            assert abs(row['mae']-np.mean(abs(errors))) < 1.e-11
            assert abs(row['rmse']-np.linalg.norm(errors)/np.sqrt(8.)) < 1.e-11
            assert row['outside'] == [k for k, a in zip(test, rho) if a < x.min() or a > x.max()]
        for peer, tol in [('gpu', 1.e-5), ('orca', .0012)]:
            assert max(abs(p['cpu']['shift'][k]-p[peer]['shift'][k]) for k in test) < tol


def test_no_target_leakage(inputs):
    fits, water, chloride = inputs
    baseline = transfer.evaluate(*inputs)
    assert len(baseline['training']) == 9
    modified = {}
    for key, f in fits.items():
        r = f.regression
        y = r.shift.copy()
        y[r.names.index('fe6o4')] += 1.
        modified[key] = replace(f, regression=replace(r, shift=y))
    alternate = transfer.evaluate(modified, water, chloride)
    for case, a in alternate['results'].items():
        b = baseline['results'][case]
        assert a['predictions']['cpu']['shift'] == b['predictions']['cpu']['shift']
        assert a['predictions']['cpu']['rmse'] != b['predictions']['cpu']['rmse']
    modified[next(iter(fits))] = next(iter(fits.values()))
    with pytest.raises(ValueError, match='experimental shifts'):
        transfer.evaluate(modified, water, chloride)
