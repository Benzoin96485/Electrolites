"""Paired CPU and native GPU excited-state IC calculations."""
import numpy as np
import pytest

from benchmarks.excited_ic import CASES, lih_pair, minimum, water
from electrolites import nonradiative as nr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def _pair(cpu, gpu):
    assert cpu['spectral_backend'] == 'cpu' and gpu['spectral_backend'] == 'gpu'
    assert gpu['backend'] == 'gpu' and gpu['response_residual'] < 1e-8
    a, b = cpu['cartesian_nac'], gpu['cartesian_nac']
    sign = np.sign((a*b).sum())
    np.testing.assert_allclose(a, sign*b, atol=2e-7, rtol=0.)
    np.testing.assert_allclose(b.sum(axis=0), 0., atol=2e-9)
    np.testing.assert_allclose(cpu['e00'], gpu['e00'], atol=.002, rtol=0.)
    np.testing.assert_allclose(cpu['rate'], gpu['rate'], rtol=3e-6)
    return sign


@pytest.mark.parametrize('name', CASES)
def test_native(name):
    td, other = water(name), water(name, gpu=True)
    assert isinstance(other.xy[0][0], cp.ndarray)
    args = dict(state=2 if td.singlet else 3, final=1)
    opts = dict(args, gamma=100., sigma=60., temperature=400.)
    rates = [nr.ic_from_td(td, **opts), nr.ic_from_td(other, **opts, spectral_backend='gpu')]
    sign = _pair(*rates)
    for key in ('initial_gradient', 'final_gradient'):
        np.testing.assert_allclose(rates[0][key], rates[1][key], rtol=0., atol=2e-7)
    raw, raw_gpu = [nr.nacme(t, **args, etf=False) for t in (td, other)]
    np.testing.assert_allclose(raw, sign*raw_gpu, rtol=0., atol=2e-7)


def test_two_minima():
    surfaces = [minimum(i) for i in (1, 4)]
    _pair(lih_pair(surfaces), lih_pair(surfaces, gpu=True, spectral_backend='gpu'))
