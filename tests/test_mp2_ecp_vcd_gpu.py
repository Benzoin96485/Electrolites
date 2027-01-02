"""Device MP2 Hessians, polar tensors and derivative overlaps with scalar ECPs."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_ri_vcd import POINT, ri
from electrolites import mp2_vcd
from test_mp2_ecp_magnetizability import cluster

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('path,gauge', [('center', 'common'), ('straight', 'london')])
@pytest.mark.parametrize('method,aux,frozen', [('exact', None, 0), ('j', ri.PAIR, 0),
                                                ('jk', ri.PAIR, 1)])
def test_device(path, gauge, method, aux, frozen, monkeypatch):
    mf = ri.solve(cluster(), method=method)
    obj = mf.to_gpu()
    monkeypatch.setattr(obj, 'to_cpu', lambda: pytest.fail('CPU reference conversion'))
    opts = dict(ecp_path=path, gauge=gauge, auxbasis=aux, frozen=frozen, origin=POINT)
    a, b = (mp2_vcd.kernel(x, **opts) for x in (mf, obj))
    assert b['backend'] == 'gpu' and b['ecp_path'] == path
    assert max(b['response_residual'], b['hessian_asymmetry']) < 1.e-9
    for name in ('hessian', 'gradient', 'apt', 'apt_velocity', 'apt_expectation', 'aat',
                 'e_corr', 'dipole', 'dipole_expectation'):
        assert_allclose(b[name], a[name], rtol=0., atol=1.e-9)
    for key in ('length', 'velocity', 'expectation'):
        for name in ('rotatory_strength', 'frequency', 'ir_intensity'):
            assert_allclose(b[key][name], a[key][name], rtol=2.e-9, atol=1.e-6)
