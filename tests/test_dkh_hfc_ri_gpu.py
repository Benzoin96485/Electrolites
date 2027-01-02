"""RI-JK and RI-J hyperfine response on CUDA, including the odd exchange kernel."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import dkh_hfc_grad as demo
from electrolites import dkh_hfc


cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.fixture(scope='module', autouse=True)
def gpu_backend():
    from electrolites import fastdfj, xc_omega  # noqa: F401
    xc_omega.apply()


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('label', ['hf1', 'pbe0', 'cam', 'cpcm', 'one-electron'])
def test_same_orbitals(label, only):
    opts = dict(demo.CASES[label])
    mag = opts.pop('magnetization', 'charge')
    host = demo.solve(fit=True, only_dfj=only, **opts)
    device = host.to_gpu()
    assert isinstance(device.mo_coeff, cp.ndarray)
    assert bool(device.only_dfj) == only
    fit, cache = device.with_df, device.with_df._cderi
    kwargs = dict(atoms=[1, 0], conv_tol=1.e-11, magnetization=mag)
    xyz = None if label == 'hf1' else demo.sc.ref.DIRECTION
    for func, fields, prefix in [(dkh_hfc.analyze, {}, ''),
                                 (dkh_hfc.gradients, dict(directions=xyz), 'd')]:
        expected = func(host, **kwargs, **fields)
        actual = func(device, **kwargs, **fields)
        assert actual['backend'] == 'gpu' and actual['response_residual'] < 1.e-8
        for key in demo.KEYS:
            assert_allclose(actual[prefix+key], expected[prefix+key], atol=5.e-6, rtol=2.e-7)
    assert device.with_df is fit and fit._cderi is cache


@pytest.mark.parametrize('only', [False, True])
def test_native_displacements(only):
    r = demo.check(fit=True, only_dfj=only, steps=(1,), gpu=True, **demo.CASES['hf2'])
    assert max(r['1'].values()) < 2.e-5
