"""Packed GOSTSHYP contributions in device-side GFN SCF and stability."""
import pytest

from benchmarks import gfn_gostshyp_orca as ref
from test_gfn import gfn
from test_gfn_gostshyp_orca import verify


@pytest.mark.parametrize('key', [k for k, c in ref.CASES.items()
                                 if not c.failed and not c.offset and c.pressure == 2.])
def test_cuda_gostshyp(gfn, key):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    verify(key, 'cuda')


@pytest.mark.parametrize('cavity', ref.pv.CAVITIES.values())
def test_cuda_pressure_oh(gfn, cavity):
    import torch
    from test_gfn_gostshyp import verify_oh
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    verify_oh(gfn, cavity, 'cuda')
