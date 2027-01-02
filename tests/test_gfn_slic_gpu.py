"""GPU implicit SLIC field, charge and material derivatives in native GFN."""
import pytest

from benchmarks import gfn_slic_orca as ref
from test_gfn import gfn
from test_gfn_slic_orca import verify, material


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')


@pytest.mark.parametrize('key', [k for k, c in ref.CASES.items() if not c.failed])
def test_native_slic_cuda(gfn, key):
    require_cuda()
    verify(key, 'cuda')


@pytest.mark.parametrize('key', ['2/formate', '2/custom'])
def test_material_cuda(gfn, key):
    require_cuda()
    material(gfn, key, 'cuda')


@pytest.mark.parametrize('key', ['1/water', '2/custom', '2/mix'])
def test_response_cuda(gfn, key):
    from test_gfn_slic import verify_response
    require_cuda()
    verify_response(gfn, key, 'cuda')


@pytest.mark.parametrize('temp', [300, 600, 1500])
def test_spin_cuda(gfn, temp):
    from test_gfn_slic import verify_spin
    require_cuda()
    verify_spin(gfn, temp, 'cuda')
