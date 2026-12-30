"""CUDA controls for the local EE-ADC(2) electronic matrix and vibronic bridge."""
import inspect

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_ic as control
from benchmarks.adc_degenerate import probe
from electrolites import adc_ee, adc_ic, radc_grad, uadc_grad

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


def _device(monkeypatch, module):
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host EE diagonalization')

    target = module.response
    signature = inspect.signature(target)
    calls = []

    def response(*args, **kwargs):
        fields = signature.bind(*args, **kwargs).arguments
        assert fields['xp'] is cp
        if fields['vectors'] is not None:
            assert isinstance(fields['vectors'], cp.ndarray)
        calls.append(fields.get('expected_skew') is not None)
        return target(*args, **kwargs)

    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    monkeypatch.setattr(module, 'response', response)
    return calls


@pytest.mark.parametrize('name,fit,jk', [
    ('LiH', False, False), ('H2O-T', True, False), ('NH2', True, True)])
def test_device_matrix(name, fit, jk, monkeypatch):
    calls = _device(monkeypatch, radc_grad if name == 'LiH' else uadc_grad)
    if fit:
        from electrolites import _charged_host

        def forbidden(*args, **kwargs):
            raise AssertionError('fitted ADC response used the host AO derivative contractor')

        monkeypatch.setattr(_charged_host, '_derivative', forbidden)
    etf, raw = control.check(name, fit=fit, jk=jk, gpu=True)
    assert etf['error'] < 2.e-8 and raw['error'] < 2.e-8
    assert etf['commutator_residual'] < 1.e-8
    k = len(etf['roots'])
    assert sum(calls) == k*(k-1)


@pytest.mark.parametrize('name,fit', [('NH3', True), ('CH3', False)])
def test_device_transport_and_dynamics(name, fit, monkeypatch):
    cpu, ids = control.case(name, fit=fit, jk=True)
    opts = dict(hessian=np.diag(np.linspace(.12, .24, 3*cpu.mol.natm)), modes=(0, 3))
    u = np.array([.6, 0., .8j])
    times = np.linspace(0., 1., 7)
    x = adc_ic.dynamics(cpu, ids, times, levels=(4, 5), initial=u, **opts)
    calls = _device(monkeypatch, uadc_grad if name == 'CH3' else radc_grad)
    gpu, _ = control.case(name, fit=fit, jk=True, gpu=True)
    q = adc_ic.transport(cpu, gpu, ids)['rotation']
    y = adc_ic.dynamics(gpu, ids, times, levels=(4, 5), initial=q @ u, spectral_backend='gpu',
                        **opts)
    assert y['backend'] == y['spectral_backend'] == 'gpu' and any(calls)
    z = np.einsum('ai,bj,abxy->ijxy', q, q, y['gradient_matrix'])
    assert_allclose(x['gradient_matrix'], z, atol=2.e-8, rtol=0.)
    assert_allclose(x['electronic_density'], q.T @ y['electronic_density'] @ q, atol=2.e-8)
    assert_allclose(y['electronic_density'], control.exponential(y, q @ u), atol=3.e-11)
    f = probe(gpu.mol)[0]
    scan = adc_ic.stencil(gpu, ids, f, order=2, step=6.e-5)
    assert scan['backend'] == 'gpu' and scan['rank_verified']
    target = np.einsum('ijax,ax->ij', y['gradient_matrix'], f)
    assert_allclose(scan['directional_matrix'][..., 0], target, atol=5.e-8, rtol=0.)


@pytest.mark.parametrize('levels', [None, 4])
def test_device_rate(levels):
    kw = dict(modes=[0, 1], levels=levels, hessian=np.diag(np.linspace(.08, .17, 12)),
              gamma=210.)
    a, b = [adc_ic.subspace(control.case('NH3', fit=True, gpu=gpu)[0], (1, 2), 0,
                            spectral_backend='gpu' if gpu else 'cpu', **kw)
            for gpu in (False, True)]
    assert b['backend'] == b['spectral_backend'] == 'gpu'
    assert_allclose(a['initial_slope_rms'], b['initial_slope_rms'], atol=2.e-5, rtol=0.)
    assert_allclose(a['rate'], b['rate'], atol=1.e-6, rtol=2.e-7)
