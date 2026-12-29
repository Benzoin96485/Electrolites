"""Check complete orbital multiplets on CUDA with arbitrary root phases."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.local_eom_multiplets import CASES, GAP, _model, _solve, _system
from electrolites import local_uee_pair as uee
from test_local_ee_pair_links_gpu import backend

__all__ = ['backend']


@pytest.fixture(scope='module')
def refs():
    return {name: _system(name)[0] for name in CASES}


def _check(label, p, q, sp, cut, n, **opts):
    if cut:
        with pytest.raises(RuntimeError, match='widen the window'):
            _solve(q, sp, cut, window_gap=GAP, **opts)
    x, y = [_solve(op, sp, n, window_gap=GAP, estimate=True, **opts) for op in (p, q)]
    assert_allclose(x.energies, y.energies, atol=1e-8, rtol=0.)
    assert_allclose(x.window_separation, y.window_separation, atol=1e-8, rtol=0.)
    assert_allclose(x.external.spectrum, y.external.spectrum, atol=1e-8, rtol=0.)
    for left in (False, True):
        assert_allclose(x.subspace_cosines(y, range(n), left=left), 1., atol=1e-9, rtol=0.)
    # H transforms in the *dual* of a right row basis.
    change = x.left @ y.right.T
    m = np.linalg.solve(change, x.external.effective @ change)
    assert_allclose(m, y.external.effective, atol=1e-8, rtol=0.)
    print(label, n, 'E', np.max(abs(x.energies-y.energies)),
          'matrix', np.max(abs(m-y.external.effective)),
          'spectrum', np.max(abs(x.external.spectrum-y.external.spectrum)))


@pytest.mark.parametrize('label', ('S', 'T', 'U'))
def test_neutral(backend, refs, label):
    if label == 'U':
        ref = refs['nh']
        p, q = [uee.Problem(ref, mode='projected', batch_mb=128., **b) for b in ({}, backend)]
        sp, cut, n = p.local_space(), 1, 2
    else:
        p, sp, _ = _model(refs['hf'], label)
        q = _model(refs['hf'], label, **backend)[0]
        _, cut, n = CASES['hf'][label]
    _check(label, p, q, sp, cut, n)
    if q.graph_info:
        assert q.graph_info.replays > 0 and not q.graph_info.fallback


@pytest.mark.parametrize('name,label', [(name, key) for name, cases in CASES.items()
                                        for key in cases if key not in ('S', 'T')])
def test_charged(refs, name, label):
    cp = pytest.importorskip('cupy')
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        devices = 0
    if not devices:
        pytest.skip('CUDA is required')
    ref = refs[name]
    p, sp, _ = _model(ref, label)
    q = _model(ref, label, backend='gpu')[0]
    _, cut, n = CASES[name][label]
    _check(label, p, q, sp, cut, n, method='auto')
