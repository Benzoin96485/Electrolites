"""Converted and independently optimized scalar RI-J response on CUDA."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.scalar_property_rij import CASES, check, demo

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.fixture(scope='module', autouse=True)
def gpu_backend():
    from electrolites import fastdfj, xc_omega  # noqa: F401
    xc_omega.apply()


@pytest.mark.parametrize('label', [
    'x2c', 'dkh2', 'x2c-rsh', 'dkh2-pcm', 'zora', 'x2c-uhf1'])
def test_device(label):
    mf = demo.solve(0., fit=True, only_dfj=True, **CASES[label])
    dev = mf.to_gpu()
    assert isinstance(dev.mo_coeff, cp.ndarray) and dev.only_dfj
    fit, cderi = dev.with_df, dev.with_df._cderi
    xyz = None if label == 'x2c' else demo.ref.DIRECTION
    reference = demo.response(mf, directions=xyz)
    actual = demo.response(dev, directions=xyz)
    assert dev.with_df is fit and dev.with_df._cderi is cderi
    for a, b in zip(reference, actual, strict=True):
        assert b['backend'] == 'gpu' and b['response_residual'] < 1.e-8
        assert a.keys() == b.keys()
        for key, value in a.items():
            if isinstance(value, np.ndarray):
                p = a['prefactor'] if key.startswith('dA') else 1.
                assert_allclose(value/p, b[key]/p, atol=5.e-8, rtol=0.)


def test_device_displacements():
    errors, = check('x2c', gpu=True).values()
    assert max(errors.values()) < 2.e-7
