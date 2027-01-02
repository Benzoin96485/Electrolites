"""Same variational surface field for direct, RI-J and RI-JK CPU and GPU calculations."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import magnetic_pcm as bench
from electrolites import magnetizability as mag, nmr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('method,fit,spin', bench.CASES)
def test_device(method, fit, spin):
    pair = [bench.nmr_ri.solve(bench.FIT[fit], spin, 'gaussian', gpu=gpu, method=method)
            for gpu in (False, True)]
    assert all(mf.converged for mf in pair)
    field = pair[1].with_solvent._intermediates
    before = field['q_sym'].copy()
    for calculate, limit in ((mag.magnetizability, 1.e-6), (mag.rotational_g, 1.e-5),
                             (mag.spin_rotation, 1.e-3), (nmr.shielding, 1.e-4)):
        a, b = (calculate(mf) for mf in pair)
        assert b['backend'] == 'gpu'
        assert_allclose(a['total'], b['total'], atol=limit, rtol=0.)
    a, b = (nmr.spin_spin(mf, [(0, 1)], max_rhs=2) for mf in pair)
    assert b['backend'] == 'gpu' and b['residual'] < 1.e-8
    for key in a['K']:
        assert_allclose(a['K'][key], b['K'][key], atol=2.e-5, rtol=2.e-6)
    cp.testing.assert_array_equal(before, field['q_sym'])
