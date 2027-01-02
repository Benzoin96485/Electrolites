"""Equilibrium PCM in DKH SOC response on CUDA."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.dkh_hfc_pcm import CASES, check, demo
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


@pytest.mark.parametrize('label', ['cosmo', 'ief', 'ssvpe', 'cosmo-ri', 'ief-rij',
                                   'ssvpe-rij', 'ief-cam', 'single'])
def test_gradient(label):
    params = dict(CASES[label])
    mag = params.pop('magnetization', 'charge')
    mf = demo.solve(solvent='gaussian', **params)
    dev = mf.to_gpu()
    assert isinstance(dev.mo_coeff, cp.ndarray)
    model = dev.with_solvent
    saved = model._intermediates, model.surface, model.equilibrium_solvation
    opts = dict(atoms=[2, 0], magnetization=mag, conv_tol=1.e-11)
    xyz = None if label == 'cosmo' else demo.sc.ref.DIRECTION
    for fn, kw, prefix in [(dkh_hfc.analyze, {}, ''),
                           (dkh_hfc.gradients, dict(directions=xyz), 'd')]:
        a = fn(mf, **opts, **kw)
        b = fn(dev, **opts, **kw)
        assert b['backend'] == 'gpu' and b['response_residual'] < 1.e-8
        assert a['solvent'] == b['solvent']
        for key in demo.KEYS:
            assert_allclose(a[prefix+key], b[prefix+key], atol=5.e-6, rtol=1.e-7)
    assert model._intermediates is saved[0] and model.surface is saved[1]
    assert model.equilibrium_solvation == saved[2]


def test_native():
    row = check('cosmo', gpu=True)
    assert max(row['1'].values()) < 5.e-5
