"""CUDA CIS targets, independently formed TDA and complete determinant spectra."""
import numpy as np
import pytest

from benchmarks import adc_cis_homing as controls
from benchmarks import radc_triplet
from electrolites import adc_cis_homing as h

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture
def cis_device(monkeypatch):
    original = h._cis_matrix
    calls = []

    def matrix(adc, triplet):
        a = original(adc, triplet)
        assert isinstance(a, cp.ndarray) and a.dtype == cp.float64
        calls.append(a.shape)
        return a

    monkeypatch.setattr(h, '_cis_matrix', matrix)
    yield
    assert len(calls) == 1


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical', 'singlet_core', 'triplet_core'])
@pytest.mark.parametrize('fit', [True, False])
def test_projectors(mode, fit, cis_device):
    controls.tiny(mode, fit, gpu=True)


@pytest.mark.parametrize('mode', ['singlet_core', 'triplet_core'])
@pytest.mark.parametrize('corr,both', [(False, True), (True, False), (True, True)])
def test_nonprefix_core(mode, corr, both, cis_device):
    controls.tiny(mode, True, gpu=True, solver='rootwise', corr=corr, both=both)


@pytest.mark.parametrize('solver', ['auto', 'lanczos'])
def test_multiplet(solver, cis_device):
    mf = radc_triplet.reference('lih')
    obj = h.select(mf, [2, 0], nroots=2, solver=solver, gpu=True)
    assert obj.matches == obj.cis_groups == ((1, 2), (0,))
    assert len(obj.adc.E) == 3 and np.ptp(obj.adc.E[1:]) < 1.e-11
    assert obj.windows[-1].attempts == (2, 3)
    assert isinstance(obj.cis_vectors, np.ndarray)
