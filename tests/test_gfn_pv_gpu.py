"""Native GFN CUDA energies and electronic gradients with CPU cavity work."""
import pytest

from benchmarks import gfn_pv_orca as ref
from test_gfn import gfn
from test_gfn_pv_orca import verify


@pytest.mark.parametrize('name', [
    k for k, case in ref.CASES.items() if not case.offset and case.pv is not None])
def test_cuda_pv(gfn, name):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    verify(name, 'cuda')
