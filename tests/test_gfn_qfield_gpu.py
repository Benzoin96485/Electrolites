"""Native QField replay and independent field derivatives on CUDA."""
import pytest

from benchmarks import gfn_qfield_orca as ref
from test_gfn import gfn
from test_gfn_moist_fod_gpu import require_cuda
from test_gfn_qfield import check_field
from test_gfn_qfield_orca import verify


@pytest.mark.parametrize('key', ref.SERIES)
def test_native_cuda(gfn, key):
    require_cuda()
    verify(key, 'cuda')


@pytest.mark.parametrize('key', ['gfn1', 'hot', 'nonlinear', 'anion', 'sp2', 'cosmo'])
def test_field_cuda(gfn, key):
    require_cuda()
    check_field(gfn, key, 'cuda')
