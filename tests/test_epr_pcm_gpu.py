"""Equilibrium PCM and London EPR on the device."""
import pytest
from numpy.testing import assert_allclose

from tests.test_epr_current import GRID, ORIGIN
from tests.test_epr_pcm import KS, bench, epr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('model,fit,xc', KS)
def test_response(model, fit, xc):
    pair = [bench.solve(model, fit, xc=xc, gpu=gpu) for gpu in (False, True)]
    field = pair[1].with_solvent._intermediates
    q = field['q_sym'].copy()
    for origin in ('giao', ORIGIN):
        a, b = (epr.g_tensor(mf, origin) for mf in pair)
        for k in a.contributions:
            assert_allclose(b.contributions[k], a.contributions[k], atol=1.e-2, rtol=1.e-7)
    a, b = (epr.hyperfine_soc(mf, [0]) for mf in pair)
    assert_allclose(b.A, a.A, atol=1.e-5, rtol=1.e-6)
    a, b = (epr.hyperfine_gauge(mf, [0], gauge_2e=True, grid=GRID) for mf in pair)
    assert_allclose(b.A, a.A, atol=1.e-5, rtol=1.e-6)
    cp.testing.assert_array_equal(q, field['q_sym'])
