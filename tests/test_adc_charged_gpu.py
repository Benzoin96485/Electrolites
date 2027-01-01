"""CUDA charged spectra against explicit spin-orbital determinant matrices."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_charged as controls, radc_triplet
from electrolites import _adc_symmetric, adc_charged as ions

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
    original = _adc_symmetric.solve_block
    calls = []

    def device(es, sigma, diag, *args, **kwargs):
        assert kwargs['xp'] is cp and isinstance(diag, cp.ndarray)
        result = original(es, sigma, diag, *args, **kwargs)
        assert isinstance(result[1], cp.ndarray)
        calls.append(es.method_type)
        return result

    monkeypatch.setattr(_adc_symmetric, 'solve_block', device)
    yield
    assert calls and set(calls) <= {'ip', 'ea'}


@pytest.mark.parametrize('uhf', [False, True])
@pytest.mark.parametrize('sector', ['ip', 'ea'])
@pytest.mark.parametrize('fit', [False, True])
def test_complete_spectra(uhf, sector, fit):
    controls.tiny(uhf, sector, fit, gpu=True)


@pytest.mark.parametrize('sector,dim', [('ip', 130), ('ea', 93)])
def test_methylene_triplet(sector, dim):
    assert controls.triplet(sector, gpu=True)['roots'] == dim


@pytest.mark.parametrize('uhf', [False, True])
@pytest.mark.parametrize('sector', ['ip', 'ea'])
@pytest.mark.parametrize('solver', ['lanczos', 'rootwise', ions.Rootwise(method='lanczos')])
def test_iterative(uhf, sector, solver):
    controls.tiny(uhf, sector, True, gpu=True, solver=solver, complete=False)


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_both_spin_blocks(sector):
    mf = radc_triplet.reference('water')
    r = ions.solve(mf, sector, solver='rootwise', gpu=True)
    u = ions.solve(mf.to_uhf(), sector, solver='rootwise', gpu=True)
    assert u.window_sizes == (1, 2)
    assert len(u.rootwise_history) == 2
    assert all(set(x) == {'alpha', 'beta'} for x in u.rootwise_history)
    assert isinstance(u._adc_es.U, cp.ndarray)
    for obj in (r, u):
        assert all(isinstance(x, np.ndarray) for x in (obj.E, obj.U, obj.P, obj.dyson))
        assert len(obj.E) == obj._adc_es.U.shape[1]
    for order in (0, 1):
        assert_allclose(r.pole_groups[0].density(order), u.pole_groups[0].density(order),
                        atol=2.e-9)
