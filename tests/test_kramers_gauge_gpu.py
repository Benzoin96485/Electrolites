"""GPU field, closed core and transition 2-RDM for the Kramers pair gauge."""
import pytest
from numpy.testing import assert_allclose

from electrolites import kramers
from test_kramers_gauge import GRID, field_control, model


@pytest.fixture(scope='module')
def gpu():
    cp = pytest.importorskip('cupy')
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available:
        pytest.skip('needs CUDA')
    pytest.importorskip('gpu4pyscf')
    return cp


def test_field(gpu):
    field_control(gpu)


@pytest.mark.parametrize('core,ras,complex_ci', [(False, False, True), (True, True, False)])
def test_cpu_gpu(gpu, core, ras, complex_ci):
    it = model(core, ras, complex_ci)
    cpu, device = (kramers.hyperfine_gauge_2e(it, 0, grid=GRID, backend=backend)
                   for backend in ('cpu', 'gpu'))
    assert_allclose(device, cpu, atol=1.e-11, rtol=0)
    if not complex_ci:
        a, b = (kramers.kramers_tensors(it, atoms=[0], gauge_2e=True, gauge_grid=GRID,
                                        gauge_backend=backend).hyperfine[0]
                for backend in ('cpu', 'gpu'))
        assert_allclose(a.parts['gauge_2e'], b.parts['gauge_2e'], atol=1.e-13, rtol=0)
