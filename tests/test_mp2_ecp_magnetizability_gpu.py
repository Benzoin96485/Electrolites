"""Valence MP2 response with fitted and conventional device references."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_london_magnetizability import POINT, mag, ri
from test_mp2_ecp_magnetizability import cluster

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('path', ['center', 'straight'])
@pytest.mark.parametrize('method,aux,frozen', [('exact', None, 0), ('j', ri.PAIR, 0),
                                                ('jk', ri.PAIR, 1)])
def test_device(path, method, aux, frozen, monkeypatch):
    mf = ri.solve(cluster(), method=method)
    device = mf.to_gpu()
    monkeypatch.setattr(device, 'to_cpu', lambda: pytest.fail('CPU reference conversion'))
    opts = dict(gauge='london', ecp_path=path, auxbasis=aux, frozen=frozen,
                origin=POINT, c_os=1.2, c_ss=1./3.)
    a, b = (mag.kernel(obj, **opts) for obj in (mf, device))
    assert b['backend'] == 'gpu' and b['ecp_path'] == path
    assert max(b['response_residual'], b['asymmetry']) < 1.e-10
    for key in ('total', 'scf', 'corr', 'diamagnetic', 'paramagnetic', 'principal',
                'response', 'explicit', 'e_corr'):
        assert_allclose(a[key], b[key], atol=2.e-10, rtol=1.e-10)
