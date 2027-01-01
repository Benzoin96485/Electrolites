"""Device contractions, tilted axes, and NOCV profiles against host SCFs."""
import numpy as np
import pytest

from electrolites import eda_displacement as cd
from test_eda_displacement import carbon

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def same(a, b, atol):
    for key in ('electrons', 'first_moment', 'density', 'charge'):
        assert isinstance(getattr(b, key), (np.ndarray, np.floating))
        np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=atol, rtol=0.)


@pytest.mark.parametrize('cart', [True, False])
def test_device(cart):
    mol, dm = carbon(cart)
    z = np.linspace(-8., 8., 603)
    axis, origin = np.array([.11, .78, -.39]), [.4, -.1, .02]
    a = cd.project(mol, dm, z, axis=axis, origin=origin)
    b = cd.project(mol, cp.asarray(dm), cp.asarray(z), axis=cp.asarray(axis),
                   origin=origin, block_size=128)
    same(a, b, 3.e-11)


@pytest.mark.parametrize('case', ['hh', 'nh'])
def test_gpu_scf(case):
    from benchmarks.eda_displacement_orca import calculate
    z = np.linspace(-7, 7, 101)
    a, b = [cd.analyze(calculate(case, gpu), z, max_groups=2,
                       axis=[0., .07, 1.]) for gpu in (False, True)]
    for stage in ('pauli', 'orbital', 'total', 'unresolved'):
        same(getattr(a, stage), getattr(b, stage), 3.e-7)
    for (g, x), (h, y) in zip(a.groups, b.groups, strict=True):
        assert g.indices == h.indices
        same(x, y, 3.e-7)
