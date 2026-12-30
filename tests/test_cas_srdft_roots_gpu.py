"""CUDA tests for the state-specific coupled orbital, CI and grid response."""
import numpy as np
import pytest

from benchmarks.cas_srdft_grad import solve as native
from benchmarks.cas_srdft_roots import CASES, solve
from electrolites.cas_srdft_response import response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no CUDA device', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no CUDA driver', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case', ['ion', 'free', 'water', 'full', 'vwn'])
def test_device_arrays_and_cpu_comparison(case, monkeypatch):
    from electrolites import cas_srdft_response as roots
    sr = solve(**CASES[case])
    record = []
    original = roots._solve

    def coupled(ref, h, packed, b, kernel, rhs, *args):
        assert all(isinstance(x, cp.ndarray) for x in (h, packed, b, kernel.matrix, rhs))
        record.append(h.shape)
        return original(ref, h, packed, b, kernel, rhs, *args)

    for kind in ('ss', 'linearized'):
        cpu = response(sr, 1, kind=kind)
        with monkeypatch.context() as context:
            context.setattr(roots, '_solve', coupled)
            gpu = response(sr, 1, kind=kind, device='gpu')
        for key in ('one', 'two', 'two_lr', 'overlap', 'grid_motion', 'grid_basis', 'grid_weight'):
            v = getattr(gpu, key)
            assert isinstance(v, cp.ndarray)
            np.testing.assert_allclose(cp.asnumpy(v), getattr(cpu, key), atol=2.e-10, rtol=0.)
        np.testing.assert_allclose(gpu.gradient(), cpu.gradient(), atol=2.e-10, rtol=0.)
        np.testing.assert_allclose(gpu.dipole(), cpu.dipole(), atol=2.e-10, rtol=0.)
    assert len(record) == 2


def test_native_device_reference(monkeypatch):
    from gpu4pyscf.hessian import rks
    sr = native('lih-sa', gpu=True)
    control = solve(**CASES['lih'])
    assert sr.gpu
    with pytest.raises(ValueError, match='GPU quadrature'):
        response(sr, 0, kind='ss', device='cpu')
    events = []
    original = rks.get_dweight_dA

    def weights(*args, **kwargs):
        out = original(*args, **kwargs)
        events.append(isinstance(out, cp.ndarray))
        return out

    monkeypatch.setattr(rks, 'get_dweight_dA', weights)
    for kind in ('ss', 'linearized'):
        expected = response(control, 1, kind=kind)
        gpu = response(sr, 1, kind=kind)
        assert gpu.diagnostics['device'] == 'gpu'
        np.testing.assert_allclose(gpu.gradient(), expected.gradient(), atol=3.e-7, rtol=0.)
        np.testing.assert_allclose(gpu.dipole(), expected.dipole(), atol=3.e-6, rtol=0.)
    assert events and all(events)
