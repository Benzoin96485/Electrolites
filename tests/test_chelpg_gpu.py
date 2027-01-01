"""Device ESP contraction and blocked QR including rectangular tiles."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import chelpg_orca as native
from electrolites import chelpg

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.fixture(scope='module')
def archive():
    return json.loads(native.DATA.read_text())


@pytest.fixture(scope='module')
def states():
    return {}


@pytest.mark.parametrize('tag,name,options', list(native.cases()))
def test_native(archive, states, tag, name, options):
    if name not in states:
        seed = archive[tag].get('dm0')
        states[name] = native.reference(name, True, dm0=None if seed is None else np.asarray(seed))
    mf = states[name]
    result = chelpg.kernel(mf, return_grid=True, **options)
    assert result['backend'] == 'gpu'
    err = native.compare(result, archive[tag])
    assert err['grid'] < 5.1e-8 and err['esp'] < 1.e-8
    assert err['charges'] < (7.e-8 if options.get('dipole') else 1.e-8)
    assert result['constraint_error'] < 1.e-9


@pytest.mark.parametrize('block', [1, 3, 8, 109])
def test_device_qr(block):
    rng = np.random.default_rng(27)
    a = rng.normal(size=(8, 3))
    p = rng.normal(size=(107, 3))
    v = rng.normal(size=len(p))
    kwargs = dict(equivalent=[(2, 7)], dipole=[1., 2., 3.], fixed={0: .7})
    ref = chelpg.fit(a, p, v, -1., **kwargs)
    res = chelpg.fit(cp.asarray(a), cp.asarray(p), cp.asarray(v), -1.,
                     block_size=block, **kwargs)
    assert res['backend'] == 'gpu' and res['nfree'] == 2
    for key in ('charges', 'singular_values', 'rms', 'relative_error'):
        assert_allclose(res[key], ref[key], atol=2.e-12, rtol=0)


def test_block_size_and_density(monkeypatch):
    mf = native.reference('nh2')
    grid = chelpg.grid(mf.mol)
    cpu = chelpg.kernel(mf, equivalent=[[1, 2]], return_grid=True)
    gpu = mf.to_gpu()
    monkeypatch.setattr(gpu, 'to_cpu', lambda: pytest.fail('unexpected host SCF'))
    monkeypatch.setattr(gpu.mol, 'intor', _forbid_potential(gpu.mol.intor))
    fit = chelpg.kernel(gpu, dm=gpu.make_rdm1(), equivalent=[[1, 2]], block_size=311)
    assert_allclose(fit['charges'], cpu['charges'], atol=1.e-11, rtol=0)
    assert_allclose(chelpg.potential(gpu, cp.asarray(grid), block_size=1009),
                    cpu['potential'], atol=1.e-11, rtol=0)


def _forbid_potential(intor):
    def checked(name, *args, **kwargs):
        if 'grids' in name or 'rinv' in name:
            pytest.fail('host potential integral')
        return intor(name, *args, **kwargs)
    return checked
