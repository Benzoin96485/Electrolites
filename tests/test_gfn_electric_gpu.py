"""A100 response against native ORCA and independent field derivatives."""
import pytest

from test_gfn import gfn
from test_gfn_electric import check_field
from test_gfn_electric_orca import verify
from test_gfn_moist_fod_gpu import require_cuda
from benchmarks import gfn_electric_orca as ref


@pytest.mark.parametrize('key', ref.SERIES)
def test_native_cuda(gfn, key):
    require_cuda()
    verify(key, 'cuda')


@pytest.mark.parametrize('key', ['GFN1/water/gas/12000', 'GFN2/formate/cpcm/300',
                                 'spGFN2/fecl2/joint/5000', 'xtb-cosmo'])
def test_field_cuda(gfn, key):
    require_cuda()
    check_field(gfn, key, 'cuda')
