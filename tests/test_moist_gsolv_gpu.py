"""Both electronic Hessians on a GPU with host thermochemistry."""
import pytest

from test_moist_gsolv_orca import verify

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('name', ['water-rrho', 'nh2', 'co2', 'h2o2'])
def test_native_scf(name):
    verify(name, gpu=True)


def test_independent_relaxation():
    verify('water', 'optimize', gpu=True)
