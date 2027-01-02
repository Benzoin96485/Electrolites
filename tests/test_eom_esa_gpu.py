"""Singlet and spin-conserving EOM pair densities on device."""
import pytest
import numpy as np
from numpy.testing import assert_allclose

from benchmarks import eom_ops as bench
from electrolites import eom_ops


@pytest.mark.parametrize('charge', [2, 1, 0])
def test_gpu_ee_pairs(charge):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    from test_eom_esa import _determinants, _fci
    mf = bench.reference(charge, restricted=charge != 1)
    mc, p = bench.solve(mf, gpu=True)
    kwargs = dict(initial='all', semiclassical=True, angular_points=26, return_density=True)
    s, host = (eom_ops.transient(mc, p, gpu=flag, **kwargs) for flag in (True, False))
    assert s['backend'] == 'gpu' and host['backend'] == 'cpu'
    for key, value in s.items():
        if isinstance(value, (np.ndarray, tuple)):
            assert_allclose(value, host[key], atol=2.e-10, rtol=2.e-10, err_msg=key)
    if charge == 2:
        _fci(s, True)
    if charge == 1:
        _determinants(mc, p, s)
