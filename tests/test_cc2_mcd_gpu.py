"""Cross-device and common-origin checks for damped CC2 MCD."""
import numpy as np
import pytest

from benchmarks import cc2_mcd as bench
from electrolites.cc2_mcd import mcd
from electrolites.cc2_response import CC2

cp = pytest.importorskip('cupy')
try:
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    HAVE_GPU = False
pytestmark = pytest.mark.skipif(not HAVE_GPU, reason='needs a GPU')


@pytest.mark.parametrize('name,fit,solver', [
    ('water', None, 'direct'), ('nh2', 'def2-svp-ri', 'direct'),
    ('h4', None, 'krylov'), ('water', 'def2-svp-ri', 'krylov')])
def test_device_mcd(name, fit, solver):
    mf = bench.reference(name)
    n = bench.CASES[name][3]
    cpu, gpu = [CC2(mf, device=d, frozen=n, auxbasis=fit, solver=s)
                for d, s in [('cpu', 'direct'), ('gpu', solver)]]
    z = .075+.017j
    points = [z, -z.conjugate(), .1j, 0.]
    a, b = [mcd(q, points, origin=bench.ORIGIN, allow_unrestricted=True, derivatives=True)
            for q in (cpu, gpu)]
    for key in ('alpha', 'dalpha_dB', 'd2alpha_dB_dz', 'raw_mcd', 'dtheta_domega'):
        np.testing.assert_allclose(b[key], a[key], atol=2.e-6, rtol=2.e-7)
    assert b['unique_frequencies'] == 3 and b['residual'] < 1.e-9
    assert b['backend'] == 'gpu' and b['solver'] == solver
    assert cp.get_array_module(gpu.cc.l2, *gpu._active_coeff) is cp


def test_fresh_gpu_scf():
    a, b = [mcd(bench.molecule('water', 'sto-3g', gpu=flag), .081+.019j,
                frozen=1, auxbasis='def2-svp-ri', derivatives=True) for flag in (False, True)]
    assert b['backend'] == 'gpu'
    for key in ('alpha', 'dalpha_dB', 'd2alpha_dB_dz', 'raw_mcd'):
        np.testing.assert_allclose(a[key], b[key], atol=1.e-6, rtol=1.e-7)


def test_one_electron_poles():
    for r in bench.poles(bench.hydrogen(), np.zeros(3), gpu=True):
        assert r['tensor_error'] < 1.e-8
        assert r['slope_error'] < 1.e-8
        assert r['raw_error'] < 1.e-8
