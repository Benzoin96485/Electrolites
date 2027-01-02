"""Device nuclear derivatives for RI-J with direct exchange and equilibrium PCM."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.efg_hfc_rij import DIRECTION, check, eh, solve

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


@pytest.mark.parametrize('label,xc,pcm,moving', [
    ('nh2', None, None, True), ('water', 'pbe0', None, True),
    ('nh2', 'camb3lyp', None, True), ('water', 'tpssh', None, False),
    ('nh2', None, 'C-PCM', True), ('water', 'pbe0', 'COSMO', True),
    ('nh2', 'pbe0', 'IEF-PCM', True), ('water', None, 'SS(V)PE', True)])
def test_device(label, xc, pcm, moving):
    mf = solve(label, xc, pcm)
    dev = mf.to_gpu()
    assert dev.only_dfj
    parent, dm = dev.with_df, dev.make_rdm1().copy()
    cderi = parent._cderi
    for direction in (None, DIRECTION):
        kw = dict(atoms=[1, 0], grid_response=moving, directions=direction, tol=1.e-11)
        for a, b in zip(eh.gradients(mf, **kw), eh.gradients(dev, **kw), strict=True):
            assert b['backend'] == 'gpu'
            assert b['response_residual'] < 1.e-8
            for key, value in a.items():
                if isinstance(value, np.ndarray):
                    atol = 2.e-5 if key.startswith('dA') else 5.e-8
                    assert_allclose(b[key], value, atol=atol, rtol=0.)
    assert parent is dev.with_df and parent._cderi is cderi
    cp.testing.assert_array_equal(dm, dev.make_rdm1())


def test_displacements():
    row = check('nh2', 'pbe0', gpu=True)
    for key, err in row['errors'].items():
        assert err < (2.e-5 if key.startswith('A') else 1.e-7), key
