"""Compare the A100 force partition against the native archive."""
import pytest

from test_gfn import gfn
from test_gfn_field_forces import verify
from test_gfn_moist_fod_gpu import require_cuda
from benchmarks.gfn_electric_orca import SCANS


@pytest.mark.parametrize('key', SCANS+['spGFN2/cuhp/gas/300/fine'])
def test_force_partition_cuda(gfn, key):
    require_cuda()
    verify(key, 'z-2' if key.endswith('fine') else 'y+1', 'cuda')
