"""Verified valence windows and triplet core ranks on CUDA."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import adc_ee as controls
from benchmarks import radc_grad, radc_triplet, uadc_grad
from electrolites import adc_ee, adc_ops

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical'])
@pytest.mark.parametrize('fit', [False, True])
def test_determinants(mode, fit, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host diagonalization')

    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    if mode == 'radical':
        mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = ((0, 6), (0, 1))
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        frozen = (0, 3)
    row = controls.check(mf, 4, frozen, fit=fit, gpu=True, triplet=mode == 'triplet')
    assert row['energy'] < 1.e-9


@pytest.mark.parametrize('triplet', [False, True])
def test_group_completion(triplet):
    mf = radc_triplet.reference('ammonia' if triplet else 'lih')
    n = 2 if triplet else 6
    opts = dict(frozen=int(triplet), triplet=triplet)
    a = adc_ee.solve(mf, n, gpu=True, **opts)
    host = adc_ee.solve(mf, n, **opts)
    assert a.rank_check['counts']['backend'] == 'gpu'
    assert len(a.E) == n+1 and len(a.window_sizes) == 2
    assert isinstance(a.U, np.ndarray)
    assert_allclose(a.E, host.E, atol=1.e-10, rtol=0.)
    assert_allclose(a.P[n-1:].sum(), host.P[n-1:].sum(), atol=1.e-9, rtol=0.)
    if triplet:
        assert not a.truncated_multiplet and isinstance(a._adc_es.U, cp.ndarray)
    else:
        adc_ops.analyze(a, group_degenerate=True)


@pytest.mark.parametrize('fit', [False, True])
def test_core_triplets(fit):
    mf = radc_triplet.reference()
    controls.core_check(mf, (1, 3), (0, 6), corr=fit, both=not fit, fit=fit, gpu=True)
