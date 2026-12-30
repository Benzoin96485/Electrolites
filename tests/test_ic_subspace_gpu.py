"""Align entire manifolds before comparing native CPU and GPU IC responses."""
import pytest

from benchmarks.ic_subspace import CASES, check

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', CASES)
def test_aligned_groups(name):
    result = check(name, gpu=True, spectral_backend='gpu')
    assert result['spectral_backend'] == 'cpu' and result['gpu_spectral_backend'] == 'gpu'
    assert result['gpu_residual'] < 1e-8
    errors = result['gpu']
    assert errors['rate'] < 4e-6 and errors['e00'] < .002
    assert errors['cartesian_nac'] < 2e-7
    for key in ('transition_gradient', 'initial_gradient_matrix', 'final_gradient_matrix'):
        assert errors[key] < 2.e-7
