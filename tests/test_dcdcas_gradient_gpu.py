"""Real CUDA pole, Hessian and integral-adjoint contractions."""
import numpy as np
import pytest

from benchmarks import dcdcas_gradient as bench
from electrolites import _dcdcas_poles, dcdcas_grad

cp = pytest.importorskip('cupy')
if not cp.cuda.is_available():
    pytest.skip('CUDA device required', allow_module_level=True)


@pytest.mark.parametrize('name, options', [
    ('sa', dict(order=2, difference_dedicated=False)),
    ('beh', dict(order=2)),
    ('ch2', dict(nfrozen=1)),
    ('nh2', dict(nfrozen=1, order=0)),
    ('nh2-large', dict(nfrozen=1, order=2)),
    ('sa', dict(root=1, difference_dedicated=False, order=3)),
    ('ch2', dict(root=1, nfrozen=1, order=2)),
    ('beh', dict(root=2, difference_dedicated=False, order=2)),
    ('nh2-large', dict(root=1, nfrozen=1, order=2)),
])
def test_gpu_response(name, options, monkeypatch):
    mc = bench.reference(**bench.CASES[name])
    ref = dcdcas_grad.response(mc, **options)
    grad = ref.gradient()
    calls = dict(pole=0, hessian=0, transform=0)
    gram = _dcdcas_poles._gram
    hessian = dcdcas_grad._Stationary.hessian
    transform = dcdcas_grad._transform

    def check_gram(x, y, axis):
        assert isinstance(x, cp.ndarray) and isinstance(y, cp.ndarray)
        calls['pole'] += 1
        return gram(x, y, axis)

    def check_hessian(self):
        a = hessian(self)
        assert isinstance(a, cp.ndarray)
        calls['hessian'] += 1
        return a

    def check_transform(c, g):
        assert isinstance(c, cp.ndarray) and isinstance(g, cp.ndarray)
        calls['transform'] += 1
        return transform(c, g)

    monkeypatch.setattr(_dcdcas_poles, '_gram', check_gram)
    monkeypatch.setattr(dcdcas_grad._Stationary, 'hessian', check_hessian)
    monkeypatch.setattr(dcdcas_grad, '_transform', check_transform)
    gpu = dcdcas_grad.response(mc, device='gpu', **options)
    err = abs(gpu.gradient() - grad).max()
    print(name, err, calls)
    assert err < 1.e-10
    assert calls['pole'] >= 10 and calls['hessian'] == calls['transform'] == 1
    for key in ('one', 'two', 'overlap'):
        mat = getattr(gpu, key)
        assert isinstance(mat, cp.ndarray)
        assert np.max(abs(mat.get() - getattr(ref, key))) < 1.e-10
    assert abs(gpu.dipole() - ref.dipole()).max() < 1.e-10


@pytest.mark.parametrize('name,root,nfrozen,cutoff', [
    ('sa', 1, 0, None),
    ('sa', 1, 0, .01),
    ('ch2', 1, 1, None),
    ('beh', 2, 0, None),
    ('nh2-large', 1, 1, None),
])
def test_gpu_fitted_response(name, root, nfrozen, cutoff):
    mc = bench.reference(**bench.CASES[name], auxbasis='weigend', metric_cutoff=cutoff)
    opts = dict(root=root, nfrozen=nfrozen, density_fit=mc.with_df, order=2,
                difference_dedicated=name != 'ch2')
    cpu = dcdcas_grad.response(mc, **opts)
    gpu = dcdcas_grad.response(mc, device='gpu', **opts)
    for x in (gpu.one, gpu.two, gpu.overlap, gpu._fit.gamma, gpu._fit.lam):
        assert isinstance(x, cp.ndarray)
    terms = gpu._fit.terms(gpu.mol, [1])
    host = cpu.df_terms([1])
    for key in ('primary', 'auxiliary', 'metric'):
        assert isinstance(terms[key], cp.ndarray)
        assert np.max(abs(terms[key].get() - host[key])) < 1.e-9
    err = np.max(abs(cpu.gradient() - gpu.gradient()))
    print('DF', name, cutoff, err, gpu.diagnostics['auxiliary_rank'])
    assert err < 1.e-9
    assert np.max(abs(cpu.dipole() - gpu.dipole())) < 1.e-9
