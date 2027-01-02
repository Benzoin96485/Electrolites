"""GPU response to momentum with direct and fitted exchange."""
import pytest

from benchmarks.polar_ri_odd import CASES, check

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc,spin', CASES)
def test_fitted(only, xc, spin):
    row = check(only, xc, spin, gpu=True, frequencies=(.04, .14j))
    for key in ('velocity_static', 'velocity', 'modified_velocity', 'length_velocity',
                'dipole_dipole', 'residual'):
        assert row[key] < 1.e-5
