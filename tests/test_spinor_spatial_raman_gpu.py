"""A100/host comparisons of complex transition densities and plane derivatives."""
import numpy as np
import pytest

from benchmarks import spinor_spatial_raman as bench
from benchmarks.spinor_hessian import molecule
from electrolites import spinor_spatial_raman as spatial
from electrolites import x2c_spinor as sp

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('label,frequency,damping', [
    ('HeH', -.06, .005), ('cart', 0., .05), ('water', .06, .005), ('H2+', 0., 0.)])
def test_cross_backend(label, frequency, damping):
    m = molecule(label)
    v = bench._direction(m)
    modes = np.stack([v, v[::-1], -3.*v, 0.*v])
    options = dict(frequency=frequency, damping=damping)
    a, b = [sp.solve(m, **bench.options(12., gpu)) for gpu in (False, True)]
    x, y = [spatial.density(s, modes, **options) for s in (a, b)]
    assert isinstance(y.derivative, cp.ndarray)
    assert isinstance(y.rkb_density, cp.ndarray)
    if label != 'H2+':
        np.testing.assert_allclose(x.derivative, y.derivative.get(), atol=5.e-9, rtol=0.)
    else:
        assert x.nullity == y.nullity == 2
    for e in (None, bench.LIGHT):
        p, q = [r.project(bench.CUTS, bond=(0, 1), fractional=True, polarization=e)
                for r in (x, y)]
        assert np.max(abs(q.defect)) < 1.e-11
        np.testing.assert_allclose(p.alpha_derivative, q.alpha_derivative, atol=1.e-9, rtol=0.)
        for part in ('total', 'small', 'large'):
            for key in ('charge', 'density', 'first_moment', 'electrons'):
                u, v = [getattr(getattr(r, part).derivative, key) for r in (p, q)]
                np.testing.assert_allclose(u, v, atol=1.e-9, rtol=0.)


def test_static_kramers_pair():
    r = bench.check('H2+', gpu=True, frequency=0., damping=0.)
    assert r['nullity'] == 2
    assert max(r[k] for k in ('spectrum', 'matrix', 'polar', 'projected')) < 1.e-8


def test_zero_direction():
    state = sp.solve(molecule('HeH'), **bench.options(12., True))
    r = spatial.kernel(state, [0.], np.zeros((2, 3)))
    np.testing.assert_array_equal(r.total.derivative.charge, 0.)
