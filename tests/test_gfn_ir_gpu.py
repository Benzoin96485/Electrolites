"""Native GFN analytic atomic polar tensors on CUDA."""
import pytest

from benchmarks import gfn_ir_orca as ref
from test_gfn import gfn
from test_gfn_ir import check_ir
from test_gfn_ir_orca import verify, check_modes
from test_gfn_moist_fod_gpu import require_cuda


@pytest.mark.parametrize('key', ref.SERIES)
def test_native_cuda(gfn, key):
    require_cuda()
    verify(key, 'cuda')


@pytest.mark.parametrize('key', ['gfn1', 'hot', 'nonlinear', 'anion', 'sp2', 'cosmo'])
def test_mixed_cuda(gfn, key):
    require_cuda()
    check_ir(gfn, key, 'cuda')


@pytest.mark.parametrize('key', ['hot', 'joint'])
def test_hessian_cuda(gfn, key):
    require_cuda()
    check_modes(gfn, key, 'cuda')
