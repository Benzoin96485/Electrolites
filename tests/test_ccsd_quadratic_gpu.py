"""Device Jacobian actions, second amplitudes and CCSD beta on A100."""
import numpy as np
import pytest

cp = pytest.importorskip('cupy')
try:
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    HAVE_GPU = False
pytestmark = pytest.mark.skipif(not HAVE_GPU, reason='needs a GPU')

from benchmarks.ccsd_quadratic import exact, model, reference, two_electrons  # noqa: E402
from electrolites.ccsd_quadratic import hyperpolarizability  # noqa: E402


@pytest.mark.parametrize('kind,fit', [('rhf', False), ('rhf', True), ('uhf', True), ('rohf', True)])
def test_damped_device(kind, fit):
    mf = reference(kind)
    z = .055+.017j
    points = [(0., 0.), (z, z), (-z.conjugate(), -z.conjugate())]
    cpu, gpu = (hyperpolarizability(model(mf, fit, gpu=on), points) for on in (False, True))
    assert cpu['backend'] == 'cpu' and gpu['backend'] == 'gpu'
    assert max(gpu['residual'], cpu['residual']) < 1.e-8
    assert max(gpu['lambda_error'], cpu['lambda_error']) < 1.e-7
    assert gpu['unique_triples'] == 2
    a = gpu['beta']
    assert abs(a-cpu['beta']).max() < 2.e-5
    assert abs(a[1].imag).max() > .01
    assert np.array_equal(a[2], a[1].conj())


def test_gpu_pole():
    mc, fci = two_electrons()
    gpu = model(mc._scf, gpu=True, frozen=0)
    z = fci.root/2+.01j
    ans = hyperpolarizability(gpu, (z, z), tol=1.e-9)
    assert ans['backend'] == 'gpu'
    assert abs(ans['beta']-exact(fci, z, z)).max() < 2.e-5
