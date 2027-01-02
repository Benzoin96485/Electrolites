"""Check device AO contractions, complex subspaces and native populations."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import frontier_orca as bench
from electrolites import frontier

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('tag,name,method,basis', [x[:4] for x in bench.cases()])
def test_native_device(tag, name, method, basis):
    d = json.loads(bench.DATA.read_text())[tag]
    r = bench.run(name, method, basis, d, gpu=True)
    if 'groups' in r:
        assert r['groups'] < 2.1e-6
    else:
        assert r['scf'] < 5.1e-7


@pytest.mark.parametrize('name,method', [('water', 'RHF'), ('nh2', 'UHF')])
def test_molecular_interface(name, method):
    mf = bench.scf_state(name, method, 'def2-svp')
    del mf.DIIS
    a = frontier.kernel(mf)
    g = mf.to_gpu()
    b = frontier.kernel(g)
    assert b.backend == 'gpu'
    for key in a.channels:
        for side in ('homo', 'lumo'):
            r, s = (getattr(obj.channels[key], side) for obj in (a, b))
            assert_allclose(r.mulliken_l, s.mulliken_l, atol=1.e-12, rtol=0)
            assert_allclose(r.lowdin_l, s.lowdin_l, atol=1.e-12, rtol=0)
    c = mf.mo_coeff if method == 'RHF' else mf.mo_coeff[0]
    z = c[:, :5] @ np.fft.fft(np.eye(5), norm='ortho')
    r = frontier.project(g.mol, cp.asarray(z), overlap=g.get_ovlp())
    s = frontier.project(g.mol, c[:, :5])
    assert_allclose(r.summed(), s.summed(), atol=1.e-11, rtol=0)
