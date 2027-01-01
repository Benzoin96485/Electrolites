"""Canonical valence Raman response on a CUDA device."""
import pytest

from benchmarks import gfn_raman_orca as ref
from test_gfn import gfn
from test_gfn_moist_fod_gpu import require_cuda
from test_gfn_raman import check_mixed
from test_gfn_raman_orca import verify, check_modes


@pytest.mark.parametrize('name', ref.ir.SERIES)
def test_native(gfn, name):
    require_cuda()
    verify(name, 'cuda')


@pytest.mark.parametrize('name', ['gfn1', 'hot', 'alpb2', 'nonlinear', 'sp2', 'cosmo'])
def test_mixed(gfn, name):
    require_cuda()
    check_mixed(gfn, name, 'cuda')


@pytest.mark.parametrize('name', ['alpb2', 'nonlinear', 'sp2', 'cosmo'])
def test_frozen(gfn, name):
    require_cuda()
    check_mixed(gfn, name, 'cuda', True)


@pytest.mark.parametrize('name', ['gfn1', 'alpb2'])
def test_rebuilt_modes(gfn, name):
    require_cuda()
    check_modes(gfn, name, 'cuda')
