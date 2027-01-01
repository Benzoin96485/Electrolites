"""Kramers-paired CI comparisons on CPU, A100 and in explicit Fock space."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_noci as ref
from electrolites import spinor_noci as ci, x2c_spinor as sp


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('exact', [False, True])
@pytest.mark.parametrize('projector', ['mean_field', 'core'])
def test_fock_space(device, exact, projector):
    y = ref.check(gpu=True, exact=exact, projector=projector)
    assert y['count'] == 20
    assert max(y[k] for k in ['overlap', 'hamiltonian', 'zeeman', 'energy', 'hyperfine']) < 2.e-11
    if exact:
        assert abs(y['variational_gap']) < 1.e-12
    else:
        assert y['variational_gap'] > .01


def test_complex_batches(device):
    y = ref.check('li', gpu=True)
    assert y['count'] == 2002
    for k in ['hamiltonian', 'zeeman', 'doublet', 'energy', 'hyperfine']:
        assert y[k] < 1.e-10


def test_mixed_backends(device):
    m = ref.spinor_london.system('h3')
    x, y = [sp.solve(m, gpu=g, light_speed=12., conv_tol_grad=1.e-11) for g in (False, True)]
    opts = dict(rotations=[[.2, -.7, .31], [1., .72, -.4]])
    a = ci.solve(x, [y], batch_size=1, **opts)
    b = ci.solve(y, [x], batch_size=5, **opts)
    assert a.rank == b.rank == 6
    assert b.backend == 'gpu'
    assert isinstance(b.density(1, 0), device.ndarray)
    assert_allclose(a.energies, b.energies, atol=3.e-10, rtol=0.)
    assert_allclose(a.doublet().g, b.doublet().g, atol=1.e-10, rtol=0.)
    ma, mb = [p.magnetic_response(18., (.3, .07, .52)) for p in (a, b)]
    assert_allclose(ma.moment_mu_b, mb.moment_mu_b, atol=2.e-10, rtol=0.)


def test_open_shell_axes(device):
    a, b = [ref.scan('water', basis='sto-3g', gpu=g) for g in (False, True)]
    for left, right in zip(a['results'], b['results'], strict=True):
        assert left['rank'] == right['rank']
        assert_allclose(left['g'], right['g'], atol=1.e-8, rtol=0.)
        assert_allclose(left['h'], right['h'], atol=1.e-5, rtol=0.)
