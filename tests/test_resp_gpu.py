"""GPU density contractions and independent streamed QR for restrained fits."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import resp_orca as bench
from electrolites import resp

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.fixture(scope='module')
def states():
    return {}


@pytest.fixture(scope='module')
def data():
    return json.loads(bench.DATA.read_text())


@pytest.mark.parametrize('tag,system,opts', [(k, n, o) for k, n, o, _ in bench.cases()])
def test_native(tag, system, opts, states, data):
    if system not in states:
        states[system] = bench.reference(system, gpu=True)
    r = bench.compare(states[system], tag, opts, data[tag])
    assert r['gpu'] and r['gradient'] < 1.e-10 and r['constraints'] < 1.e-11
    if r['status']:
        assert tag == 'lif-qd' and r['unique'] and r['reproduced'] < 1.e-12
        return
    assert r['error'] < 8.e-7
    if 'replay' in r:
        assert r['replay'] < 1.e-8 and r['trajectory'] < 5.1e-7


def test_multiple_conformers():
    host, device = [], []
    for seed in (5, 8):
        rng = np.random.default_rng(seed)
        data = rng.normal(size=(6, 3)), rng.normal(size=(115, 3)), rng.normal(size=115)
        host.append(data)
        device.append(tuple(map(cp.asarray, data)))
    opt = dict(weights=.2, width=.034, equivalent=[[3, 5]], fixed={0: -.1})
    ref = resp.fit_conformers(host, 1., **opt)
    for sets, backend in ((device, 'gpu'), ([host[0], device[1]], 'mixed')):
        r = resp.fit_conformers(sets, 1., **opt, block_size=5)
        assert r['backend'] == backend
        for key in ('charges', 'objective', 'dipole', 'conformer_rms'):
            assert_allclose(r[key], ref[key], atol=2.e-11, rtol=0)


def test_unrestrained_hydrogen():
    mf = bench.reference('acetate')
    opts = dict(restrain_hydrogens=False, fixed={0: -.6}, equivalent=[(2, 3), (4, 5, 6)])
    q = resp.kernel(mf.to_gpu(), block_size=336, **opts)
    assert q['backend'] == 'gpu'
    assert_allclose(q['charges'], resp.kernel(mf, **opts)['charges'], atol=1.e-10, rtol=0)
