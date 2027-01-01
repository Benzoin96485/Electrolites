"""Device-side GFN MOIST SCFs, gradients, and occupation solutions."""
import pytest

from benchmarks import gfn_moist_orca as ref
from test_gfn import gfn
from test_gfn_moist_orca import verify


@pytest.mark.parametrize('key', [k for k, c in ref.CASES.items() if not c.failed and not c.offset])
def test_cuda_gfn_moist(gfn, key):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    verify(key, 'cuda')
