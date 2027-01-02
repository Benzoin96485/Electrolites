"""Moving ECP density, static fields and mixed responses on device."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import mp2_density_motion as md, mp2_spatial_raman as mr
from test_mp2_ecp_motion import CUTS, FIELD, MODELS, cluster, ri

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('method,aux,frozen,os,ss', MODELS)
@pytest.mark.parametrize('corr', [False, True])
def test_device(method, aux, frozen, os, ss, corr, monkeypatch):
    mol = cluster()
    cpu = ri.solve(mol, method=method)
    gpu = cpu.to_gpu()
    monkeypatch.setattr(gpu, 'to_cpu', lambda: pytest.fail('CPU reference conversion'))
    v = ri.direction(mol)
    d = np.stack([v, -v, v*.01, v*0.])
    opts = dict(auxbasis=aux, frozen=frozen, c_os=os, c_ss=ss, correlation_only=corr)
    frame = dict(bond=(0, 1), fractional=True)
    a = md.nuclear(cpu, d, **opts)
    b = md.nuclear(gpu, cp.asarray(d), **opts)
    for key in ('density', 'derivative'):
        assert isinstance(getattr(b, key), cp.ndarray)
        assert_allclose(getattr(a, key), getattr(b, key).get(), atol=2.e-9, rtol=1.e-10)

    def profiles(mf, density):
        g = density.project(CUTS, **frame)
        e = md.electric(mf, CUTS, order=3, **opts)
        r = mr.kernel(mf, CUTS, d, order=2, polarization=FIELD, **frame, **opts)
        return (g.reference, g.derivative, e.first, e.second, e.third,
                r.first.derivative, r.second.derivative)

    for host, device in zip(profiles(cpu, a), profiles(gpu, b), strict=True):
        for key in ('charge', 'density', 'first_moment', 'electrons'):
            assert_allclose(getattr(host, key), getattr(device, key), rtol=1.e-10, atol=1.e-8)
