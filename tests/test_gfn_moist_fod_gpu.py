"""A100 replay and density derivatives for GFN at finite electronic temperature."""
import pytest

from test_gfn import gfn
from test_gfn_moist_fod import thermal_fd
from test_gfn_moist_fod_orca import KEYS, verify


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')


@pytest.mark.parametrize('key', KEYS)
def test_native_xtbfod_cuda(gfn, key):
    require_cuda()
    verify(key, 'cuda')


@pytest.mark.parametrize('key', ['GFN1/fecl2/iefpcm', 'spGFN2/fecl2/joint',
                                 'spGFN2/oh/slic', 'xtb-cosmo'])
def test_response_cuda(gfn, key):
    require_cuda()
    thermal_fd(gfn, key, 'cuda')
