"""Independent A100 spin-square checks for audited, complete UHF states."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import uadc_grad
from benchmarks import uadc_spin as checks
from electrolites import _uadc_spin, adc_ee, uadc_spin

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('name,fit,corr,both', [
    ('valence', True, False, False), ('nitrogen', False, False, False),
    ('nitrogen', True, True, False), ('unequal', True, True, True),
    ('offset', False, False, True)])
def test_gpu_explicit_operator(name, fit, corr, both):
    result = checks.tiny(name, fit, corr=corr, both=both, gpu=True)
    assert result['eigenvalues'] < 2.e-9


def test_device_full_multiplet():
    result = checks.dimer(gpu=True)
    assert_allclose(result['principal'], [0., 0., 2., 2.], atol=1.e-10)


@pytest.mark.parametrize('core', [False, True])
def test_gpu_triplets(core):
    result = checks.closed(True, core, gpu=True)
    assert result['spin'] < 2.e-9


def test_only_device_contractions(monkeypatch):
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    adc = adc_ee.solve(mf, 3, ncvs=1, gpu=True)
    fn = _uadc_spin._contract
    flags = []

    def guard(data, primary, xp):
        assert xp is cp
        assert all(isinstance(a, cp.ndarray) for a in data.values())
        flags.append(primary)
        values = fn(data, primary, xp)
        assert all(isinstance(v, cp.ndarray) for v in values)
        return values

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected density or duplicate ADC solve')

    monkeypatch.setattr(adc, 'get_spin_square', forbidden)
    monkeypatch.setattr(adc, 'make_rdm1', forbidden)
    monkeypatch.setattr(adc, 'kernel', forbidden)
    monkeypatch.setattr(_uadc_spin, '_contract', guard)
    results = uadc_spin.analyze(adc, (1, 0))
    assert flags == ['ov']
    assert all(isinstance(g.matrix, np.ndarray) for g in results)
    assert_allclose([g.mean for g in results], [2.82371754, .75140867], atol=1.e-7, rtol=0.)
    adc.U[:, 0] *= -1
    with pytest.raises(ValueError, match='solver eigenvectors'):
        uadc_spin.analyze(adc, (0,))
