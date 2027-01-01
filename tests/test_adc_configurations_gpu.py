"""Spin configurations from CUDA EE solves, tested against AO determinants."""
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import adc_configurations as checks, radc_triplet
from electrolites import _adc_symmetric, adc_configurations as cfg, adc_ee

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(autouse=True)
def device(monkeypatch):
    calls = []
    solve = _adc_symmetric.solve_block

    def checked(es, sigma, diag, *args, **kwargs):
        assert kwargs['xp'] is cp and isinstance(diag, cp.ndarray)
        calls.append(len(diag))
        return solve(es, sigma, diag, *args, **kwargs)

    monkeypatch.setattr(_adc_symmetric, 'solve_block', checked)
    yield
    assert calls


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical'])
@pytest.mark.parametrize('fit', [True, False])
def test_full_and_spin_projected_spaces(mode, fit):
    checks.tiny(mode, fit, gpu=True)


@pytest.mark.parametrize('mode', ['singlet_core', 'triplet_core'])
@pytest.mark.parametrize('corr,both', product((False, True), repeat=2))
def test_core_selection(mode, corr, both):
    checks.tiny(mode, True, gpu=True, corr=corr, both=both)


def test_degenerate_group_device():
    mf = radc_triplet.reference('lih')
    a = adc_ee.solve(mf, 2, gpu=True, solver='davidson')
    g, = cfg.analyze(a, (2,))
    assert g.indices == (1, 2) and all(x.amplitude is None for x in g.entries)
    assert_allclose(g.singles+g.doubles, 2., atol=1.e-10)
    assert np.allclose([z.sum() for z in g.hole_weights], [z.sum() for z in g.particle_weights])
