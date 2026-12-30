"""Device-resident spin tensor contractions and independent SOC controls."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.adc_soc import explicit, reference
from electrolites import _adc_esa, _adc_spin, adc_ee, adc_soc, somf

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f'CUDA unavailable: {error}')


def _states(mf, gpu, n=3, **options):
    return tuple(adc_ee.solve(mf, n, gpu=gpu, triplet=t, **options) for t in (False, True))


@pytest.mark.parametrize('fit,frozen', [(False, ()), (True, (0,)), (True, (0, 6))])
def test_explicit(fit, frozen):
    mf = reference()
    a, b = _states(mf, True, auxbasis='cc-pvdz-ri' if fit else None, frozen=frozen)
    dm = adc_soc.densities(a, b)
    delta = explicit(mf, dm, frozen, fit)
    assert delta['density'] < 1.e-9
    assert delta['scf']['soc'] < 1.e-12


def test_cuda_path(monkeypatch):
    from electrolites.isc import somf_gpu
    mf = reference('formaldehyde')
    settings = dict(frozen=2, auxbasis='cc-pvdz-ri')
    a, b = _states(mf, False, **settings)
    ref = adc_soc.mix(a, b, mean_field='average', somf_device='cpu')
    calls = []

    def checked(module, name):
        original = getattr(module, name)

        def wrapper(*args, **options):
            value = original(*args, **options)
            if module is not somf_gpu:
                assert all(isinstance(x, cp.ndarray) for x in value)
            calls.append(name)
            return value
        monkeypatch.setattr(module, name, wrapper)

    def forbidden(*args, **options):
        raise AssertionError('unexpected host solve or exact two-electron SOMF')

    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    monkeypatch.setattr(somf, '_jk_p1vxp1', forbidden)
    checked(_adc_spin, 'pair')
    checked(_adc_esa, '_pair')
    checked(somf_gpu, 'jk_p1vxp1')
    x, y = _states(mf, True, **settings)
    with pytest.raises(ValueError, match='backend'):
        adc_soc.densities(a, y)
    data = adc_soc.densities(x, y)
    assert all(isinstance(z, cp.ndarray) for z in
               (data._ss, data._tt, data._ts_spin, data._tt_spin, data._mp, data._core))
    assert isinstance(data.density(1, 2), np.ndarray)
    result = data.mix(mean_field='average', somf_device='gpu')
    assert calls.count('pair') == 6
    assert calls.count('_pair') == 15
    assert calls.count('jk_p1vxp1') == 1
    assert result.metadata['backend'] == result.metadata['somf_device'] == 'gpu'
    assert_allclose(result.socc_cm, ref.socc_cm, atol=1.e-6)
    assert_allclose(result.energies, ref.energies, rtol=0., atol=2.e-10)
    assert_allclose(result.grouped()['f_length'], ref.grouped()['f_length'], atol=1.e-8)


@pytest.mark.parametrize('jkfit,adcfit', [(True, False), (False, True), (True, True)])
def test_independent_fits(jkfit, adcfit):
    mf = reference()
    if jkfit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit').run(
            conv_tol=1.e-13, conv_tol_grad=2.e-10)
    settings = dict(frozen=1, auxbasis='cc-pvdz-ri' if adcfit else None)
    a, b = [adc_soc.densities(*_states(mf, gpu, **settings)) for gpu in (False, True)]
    assert a.metadata['fitted'] == b.metadata['fitted'] == adcfit
    assert_allclose(a.mean_density('average'), b.mean_density('average'), atol=1.e-9)
    for method in ('1e', 'exact', 'ri', 'rijk', 'ri1x'):
        kw = dict(method=method, somf_auxbasis='def2-universal-jkfit')
        cpu = a.mix(somf_device='cpu', **kw)
        device = 'gpu' if method in ('exact', 'ri') else 'cpu'
        gpu = b.mix(somf_device=device, **kw)
        assert gpu.metadata['somf_device'] == device
        assert_allclose(cpu.socc_cm, gpu.socc_cm, atol=1.e-6, rtol=0.)
        assert_allclose(cpu.grouped()['f_length'], gpu.grouped()['f_length'], atol=1.e-9)
        assert_allclose(cpu.energies, gpu.energies, atol=1.e-10, rtol=0.)
