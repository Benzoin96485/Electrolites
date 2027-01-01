"""Complex two-photon action and ordered ISR contractions on device."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_df, adc_polarizability as ap, adc_two_photon as bench
from electrolites import adc_ee, adc_two_photon as tp

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', bench.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_device_complete_amplitudes(name, fit):
    r = bench.determinants(name, fit, gpu=True)
    assert r['residual'] < 1.e-9


@pytest.mark.parametrize('fit', [False, True])
def test_complex_operator(fit, monkeypatch):
    mf, frozen = ap.molecule('water')
    opts = dict(frozen=frozen, auxbasis=adc_df.RI if fit else None)
    inputs = dict(fraction=.28, damping=.02, batch_size=2, block_size=1)
    reference = tp.analyze(adc_ee.solve(mf, 3, **opts), **inputs)
    a = adc_ee.solve(mf, 3, gpu=True, **opts)
    before = a.U.copy()
    pair, solve = tp.esa._pair, cp.linalg.solve
    shifts, ordered = [], []

    def check_solve(matrix, source):
        if matrix.dtype.kind == 'c':
            assert isinstance(matrix, cp.ndarray) and isinstance(source, cp.ndarray)
            assert matrix.shape[-1] == reference.metadata['singles']
            shifts.append(len(matrix))
        return solve(matrix, source)

    def check_pair(left, right, t, s, xp):
        assert xp is cp and isinstance(right.double[1], cp.ndarray)
        rows = pair(left, right, t, s, xp)
        assert all(isinstance(x, cp.ndarray) and x.dtype.kind == 'c' for x in rows)
        ordered.append(True)
        return rows

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU reference or intermediate eigensolver')

    monkeypatch.setattr(tp.esa, '_pair', check_pair)
    monkeypatch.setattr(cp.linalg, 'solve', check_solve)
    monkeypatch.setattr(adc_ee, '_RADC', forbidden)
    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    t = tp.analyze(a, **inputs)
    assert shifts == [2, 2, 2] and len(ordered) == 18
    assert t.backend == 'gpu' and t.metadata['fitted'] is fit
    assert min(t.final_residual) >= 0. and t.final_residual.max() < 1.e-9
    assert np.array_equal(a.U, before)
    assert bench._distance(reference.first, reference.second, t)[0] < 1.e-8
    assert_allclose(t.parallel, reference.parallel, atol=1.e-9)
    with pytest.raises(MemoryError, match='workspace'):
        tp.analyze(a, max_memory=1.e-6)


def test_device_degeneracy_and_stale_vectors():
    mf, _ = ap.molecule('lih')
    a = adc_ee.solve(mf, 2, gpu=True)
    t = tp.analyze(a, [1, 2], fraction=.36, damping=.001)
    u = copy(a)
    u._adc_es = copy(a._adc_es)
    u.U = u._adc_es.U = a.U.copy()
    u.U[:, 1:] = a.U[:, 1:] @ np.array([[.6, .8], [.8, -.6]])
    rotated = tp.analyze(u, [1, 2], fraction=.36, damping=.001)
    assert rotated.groups == ((1, 2),)
    assert_allclose(t.parallel, rotated.parallel, atol=1.e-8, rtol=0.)
    u.U[:, [0, 1]] = u.U[:, [1, 0]]
    with pytest.raises(ValueError, match='final-state residual'):
        tp.analyze(u)
