"""CPU and CUDA phonon kernels feeding a common secular hyperfine spectrum."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import pnmr_relaxation as bench
from electrolites.pnmr_relaxation import PROTON_G


def test_iron_hyperfine_noise_gpu():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    a = bench.iron(intervals=400)
    b = bench.iron(intervals=400, backend='gpu')
    omega = [-1.e8, 0., 1.e8]
    assert_allclose(a.spectrum(omega), b.spectrum(omega), atol=1.e-12, rtol=1.e-10)
    x, y = a.rates(PROTON_G), b.rates(PROTON_G)
    assert np.isfinite(y.r1+y.r2)
    assert_allclose([x.r1, x.r2], [y.r1, y.r2], rtol=1.e-10)
