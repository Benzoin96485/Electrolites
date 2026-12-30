"""The one-root problem on genuine GPU4PySCF references."""
import pytest

from test_cis_single_channel import check_backend


def test_two_spin_sectors_vs_arbitrary_precision_gpu():
    cp = pytest.importorskip('cupy')
    pytest.importorskip('gpu4pyscf')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    check_backend('gpu')
