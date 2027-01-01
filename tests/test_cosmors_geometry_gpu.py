"""A100 comparisons for liquid adjoints and conductor response."""
import numpy as np
import pytest

from electrolites import cosmors_geometry as geo
from test_cosmors_geometry import profiles

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('step', [.001, None])
@pytest.mark.parametrize('x', [[.3, .2, .5], [0., 0., 1.]])
def test_gpu_adjoints(step, x, monkeypatch):
    ms = profiles()
    solves = []
    original = cp.linalg.solve

    def record(a, b):
        assert isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray)
        solves.append(b.shape)
        return original(a, b)

    monkeypatch.setattr(cp.linalg, 'solve', record)
    for call, args in ((geo.activity_derivatives, (ms, cp.asarray(x))),
                       (geo.gsolv_derivatives, tuple(ms[:2]))):
        cpu, gpu = [call(*args, step=step, backend=dev) for dev in ('cpu', 'gpu')]
        for left, right in zip(cpu['derivatives'], gpu['derivatives']):
            for key in left:
                np.testing.assert_allclose(left[key], right[key], rtol=1.e-10, atol=1.e-10)
        assert gpu['adjoint_residual'] < 1.e-11
    assert [n for k, n in solves] == [3, 2]


@pytest.mark.parametrize('radical,xc,fit,cavity', [
    (False, None, False, 'ISWIG'), (True, None, False, 'DROP'),
    (False, 'b88,p86-pz+pw', True, 'ISWIG'), (True, 'pbe', True, 'ISWIG')])
def test_device_column(radical, xc, fit, cavity):
    pytest.importorskip('gpu4pyscf')
    from test_cosmors_conductor import RADICAL, WATER, column, reference

    atoms = RADICAL if radical else WATER
    method = dict(xc=xc, fit=fit)
    opts = dict(lebedev_order=11, cavity=cavity, point_potential=not radical)
    cpu = geo.segment_response(reference(atoms, **method), **opts)
    gpu = column(atoms, dict(method, gpu=True), opts)
    assert isinstance(gpu['segments'].scf['conductor'].mo_coeff, cp.ndarray)
    for key, value in cpu['derivatives'].items():
        np.testing.assert_allclose(gpu['derivatives'][key], value, atol=1.e-6, rtol=0.)
