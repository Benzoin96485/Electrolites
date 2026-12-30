"""A100/CPU comparisons for both signs of the imaginary RKB response."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import x2c_magnetic_response as bench
from electrolites import _x2c_odd as odd, x2c_mean_field as mm
from electrolites import x2c_magnetic_response as resp


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('label', ['point', 'one', 'ch2', 'nh'])
def test_device_sources_and_response(device, label):
    mol = bench.tiny(label)
    kw = dict(light_speed=15., field=(.003, .002, -.005), conv_tol_grad=2.e-10)
    a = mm.solve(mol, **kw)
    b = mm.solve(mol, gpu=True, **kw)
    blocks, _ = resp._blocks(b._system, [0], True, b._system.max_memory)
    assert isinstance(resp._spin_orbit(b, blocks), device.ndarray)
    for _, v, o, delta, _ in odd._orbitals(b):
        assert isinstance(odd._hessian(b._system, v, o, delta), device.ndarray)
    y = resp.analyze(b, magnetization=.97)
    x = resp.analyze(a, magnetization=.97)
    assert y['backend'] == 'gpu' and y['response_residual'] < 1.e-10
    assert y['reciprocity_error'] < 1.e-11
    for key in ('A_orb_1e', 'A_orb_2e', 'A_orb_positive', 'A_orb_negative', 'A_orb',
                'A_spin', 'A_model', 'A_iso'):
        assert_allclose(y[key], x[key], rtol=2.e-8, atol=1.e-7)


def test_independent_complex_field(device):
    info = bench.probe(bench.tiny('finite'), electric=True, gpu=True)
    assert max(info['one'], info['two']) < 1.e-10
