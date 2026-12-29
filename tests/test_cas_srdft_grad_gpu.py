"""Device AO, moving-grid and fitted integral contractions for CAS-srDFT."""
import numpy as np
import pytest

from benchmarks.cas_srdft_grad import finite_differences, solve

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no CUDA device', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no CUDA driver', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case', ['water-df', 'o2-df'])
def test_gpu_reoptimized_energy_and_grid(case, monkeypatch):
    from gpu4pyscf.dft import numint
    from gpu4pyscf.hessian import rks
    from electrolites.dfmp2_grad import _AO3c

    sr = solve(case, gpu=True, level=1)
    control = solve(case, level=1)
    ref = control.nuc_grad_method()
    expected = ref.kernel()
    events = []
    derivative = _AO3c.grad

    def three_centers(kit, c1, c2, gamma, metric):
        assert all(isinstance(x, cp.ndarray) for x in (c1, c2, gamma, metric))
        events.append(('3c', kit.mol.omega))
        return derivative(kit, c1, c2, gamma, metric)

    def check_device(fn, name):
        def wrapped(*args, **kwargs):
            values = fn(*args, **kwargs)
            assert isinstance(values, cp.ndarray)
            events.append(name)
            return values
        return wrapped

    with monkeypatch.context() as context:
        context.setattr(numint, 'eval_ao', check_device(numint.eval_ao, 'ao'))
        context.setattr(rks, 'get_dweight_dA', check_device(rks.get_dweight_dA, 'weights'))
        context.setattr(_AO3c, 'grad', three_centers)
        grad = sr.nuc_grad_method()
        g = grad.kernel()
    assert sr.gpu and {'ao', 'weights', ('3c', 0.), ('3c', sr.mu)} <= set(events)
    np.testing.assert_allclose(g, expected, atol=3.e-7, rtol=0.)
    assert abs(g.sum(axis=0)).max() < 1.e-9
    for key in ('sr_xc_ao', 'sr_xc_points', 'sr_xc_weights'):
        np.testing.assert_allclose(grad.components[key], ref.components[key], atol=3.e-7, rtol=0.)
    x = np.zeros_like(g)
    x[1, 2] = 1.
    _, value, overlap = finite_differences(case, sr, x, gpu=True, level=1)
    assert overlap > .999 and abs(value-g[1, 2]) < 3.e-7
