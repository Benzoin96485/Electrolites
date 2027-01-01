"""Device checks of the frequency-batched driven density solve."""
import numpy as np
import pytest

from electrolites import aniso_dnp as dnp, aniso_hyperfine_epr as hf
from electrolites.aniso_radical_pair import Radical

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('count', [1, 2])
def test_batched_mixed_radical(count):
    sites = (hf.Nucleus(.5, 5.58, [4., -1., 8.]), hf.Nucleus(.5, -.57, [-3., 1., 3.]))
    field = [.36, -.48, .8]
    s = dnp.SolidEffect(Radical(2., sites[:count]), field, 77., dnp.Bath(2000., 1.),
                        [dnp.Bath(1.e6, 35.)]*count)
    f = np.linspace(27920., 28060., 404)
    a, b = [s.steady(f, .000016, backend=k, batch_size=103) for k in ('cpu', 'gpu')]
    np.testing.assert_allclose(a.electron, b.electron, atol=2.e-11)
    np.testing.assert_allclose(a.nuclear, b.nuclear, atol=1.e-11)
    np.testing.assert_allclose(a.enhancement, b.enhancement, atol=1.e-6)
