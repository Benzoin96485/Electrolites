"""Compare device CCSD MCD and frequency derivatives with CPU and FCI."""
import numpy as np
import pytest

from benchmarks import ccsd_mcd as bench
from electrolites.ccsd_mcd import mcd

cp = pytest.importorskip('cupy')
try:
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    HAVE_GPU = False
pytestmark = pytest.mark.skipif(not HAVE_GPU, reason='needs a GPU')


@pytest.mark.parametrize('kind,fit', [('rhf', False), ('rhf', True), ('uhf', True), ('rohf', True)])
def test_device_response(kind, fit):
    mf = bench.reference(kind)
    z = .06+.018j
    a, b = [mcd(bench.model(mf, fit=fit, gpu=device), [z, -z.conjugate()],
                derivatives=True, allow_unrestricted=True) for device in (False, True)]
    assert a['backend'] == 'cpu' and b['backend'] == 'gpu'
    assert b['unique_frequencies'] == 1
    assert max(a['residual'], b['residual']) < 1.e-8
    assert max(a['lambda_error'], b['lambda_error']) < 1.e-7
    assert np.array_equal(b['dalpha_dB'][1], b['dalpha_dB'][0].conj())
    for key in ('alpha', 'dalpha_dB', 'd2alpha_dB_dz', 'raw_mcd', 'dtheta_domega'):
        np.testing.assert_allclose(a[key], b[key], atol=5.e-6, rtol=2.e-6)


def test_two_electron_device():
    mf = bench.two_electrons('he')
    d = bench.FullCI(mf, np.zeros(3))
    w = d.terms[np.argmax(abs(d.terms[:, 1])), 0]+(-.6+1j)*.0045563
    mc = bench.model(mf, frozen=0, gpu=True)
    out = mcd(mc, w, derivatives=True, tol=2.e-9)
    for key, target in zip(('dalpha_dB', 'd2alpha_dB_dz'), d.spectrum(w)):
        assert abs(out[key]-target).max()/abs(target).max() < 1.e-6
