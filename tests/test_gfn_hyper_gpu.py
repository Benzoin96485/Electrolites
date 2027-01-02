"""CUDA static beta against independent native and finite-field controls."""
import pytest

from benchmarks import gfn_hyper_orca as ref
from test_gfn import gfn
from test_gfn_hyper import check_response
from test_gfn_hyper_orca import verify
from test_gfn_moist_fod_gpu import require_cuda


@pytest.mark.parametrize('key', ref.SERIES)
def test_native_cuda(gfn, key):
    require_cuda()
    verify(key, 'cuda')


@pytest.mark.parametrize('key', ['gfn1', 'hot', 'nonlinear', 'anion', 'sp2', 'cosmo'])
def test_response_cuda(gfn, key):
    require_cuda()
    check_response(gfn, key, 'cuda')
