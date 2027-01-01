"""Device NOCV subspace sums against independent host SCFs."""
import numpy as np
import pytest

from electrolites import eda_channels as flow
from test_eda_channels import adduct

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('counterpoise', [False, True])
def test_device(counterpoise):
    a = adduct(cp=counterpoise)
    b = adduct(cp=counterpoise, device=True)
    for method in ('lowdin', 'mulliken'):
        cpu, gpu = [flow.analyze(r, method) for r in (a, b)]
        np.testing.assert_allclose(cpu.gain, gpu.gain, atol=2.e-8)
        x, y = (z.channels['total'] for z in (cpu, gpu))
        for stage in ('promolecule', 'orthogonal', 'adduct', 'pauli', 'orbital', 'unresolved'):
            np.testing.assert_allclose(getattr(x, stage), getattr(y, stage), atol=2.e-8)
        for g, h in zip(x.groups, y.groups, strict=True):
            assert abs(g.energy-h.energy) < 2.e-8
            np.testing.assert_allclose(g.change, h.change, atol=2.e-8)
            dm = flow.subspace_density(b, h)
            assert isinstance(dm, cp.ndarray)
            np.testing.assert_allclose(flow.subspace_density(a, g), dm.get(), atol=3.e-8)
