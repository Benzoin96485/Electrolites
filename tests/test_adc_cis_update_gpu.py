"""CIS-guided simultaneous iterations and submatrix gathers on CUDA."""
import numpy as np
import pytest

from benchmarks import adc_cis_update as controls
from benchmarks import radc_triplet
from electrolites import _adc_cis, _adc_davidson, _adc_symmetric, adc_ee

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(autouse=True)
def _device(monkeypatch):
    original = _adc_davidson.solve
    build = _adc_cis.matrix
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected dense or legacy iteration')

    def solve(es, sigma, diag, *args, **kwargs):
        assert isinstance(diag, cp.ndarray)
        result = original(es, sigma, diag, *args, **kwargs)
        assert all(isinstance(x, cp.ndarray) for x in result)
        calls.append(es.davidson_info['backend'])
        return result

    def matrix(*args, **kwargs):
        result = build(*args, **kwargs)
        assert all(isinstance(x, cp.ndarray) for x in result)
        return result

    monkeypatch.setattr(_adc_symmetric, '_seeds', forbidden)
    monkeypatch.setattr(_adc_symmetric, 'dense_block', forbidden)
    monkeypatch.setattr(_adc_cis, 'matrix', matrix)
    monkeypatch.setattr(_adc_davidson, 'solve', solve)
    yield
    assert calls and set(calls) == {'gpu'}


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical', 'singlet_core', 'triplet_core'])
@pytest.mark.parametrize('fit', [False, True])
def test_independent_subspaces(mode, fit):
    controls.tiny(mode, fit, gpu=True)


@pytest.mark.parametrize('mode', ['singlet_core', 'triplet_core'])
@pytest.mark.parametrize('corr,both', [(False, True), (True, False), (True, True)])
def test_nonprefix_core(mode, corr, both):
    controls.tiny(mode, True, gpu=True, corr=corr, both=both)


@pytest.mark.parametrize('mode', [True, False])
def test_cut_pair_and_restarts(mode):
    mf = radc_triplet.reference('lih')
    options = adc_ee.Davidson(use_cis_update=mode, check_each_root=mode, ninit_s=2, ndav=3)
    result = adc_ee.solve(mf, 2, solver=options, gpu=True)
    assert result.window_sizes == (2, 3)
    assert np.ptp(result.E[1:]) < 1.e-10
    for info in result.davidson_history:
        assert info['restarts'] > 0 and info['max_space'] == 3*info['roots']
        assert info['cis_guess'] == 2*info['requested']
        assert info['max_residual'] < 1.e-9
