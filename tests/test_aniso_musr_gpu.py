"""Match device and host polarizations, including signed cross-channel phases."""
import numpy as np
import pytest

from electrolites import aniso_musr as mu

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('powder', [False, True])
def test_same_detector_signal(powder):
    sites = [mu.Site(.5, 40.), mu.Site(1., -10., [.17, .21, -.38]),
             mu.Site(1.5, 9.), mu.Site(.5, 42.)]
    xyz = np.random.default_rng(8).normal(size=(5, 3))
    model = mu.Cluster.dipolar(sites, xyz)
    kw = dict(powder=True) if powder else dict(field_t=[.002, .001, -.0022],
                                              detector=[0., 1., 0.], preparation=[1., 0., 0.])
    t = np.linspace(0., 8., 23)
    cpu = model.polarization(t, **kw)
    gpu = model.polarization(t, backend='gpu', **kw)
    np.testing.assert_allclose(cpu, gpu, atol=4.e-12, rtol=0.)
