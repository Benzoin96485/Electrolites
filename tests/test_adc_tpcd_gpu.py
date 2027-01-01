"""Twelve-source propagation and chiral contractions on device."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_tpcd as bench
from electrolites import adc_ee, adc_tpcd as tp

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', bench.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_complete_response(name, fit):
    row = bench.determinants(name, fit, gpu=True)
    assert row['residual'] < 1.e-9


@pytest.mark.parametrize('fit', [False, True])
def test_schur_and_operator_device(fit, monkeypatch):
    mf = bench.radc_cvs.reference(bench.H4)
    opts = dict(auxbasis=bench.adc_df.RI if fit else None)
    ref = tp.analyze(adc_ee.solve(mf, 4, **opts))
    a = adc_ee.solve(mf, 4, gpu=True, **opts)
    before = a.U.copy()
    pair, solve = tp.esa._pair, cp.linalg.solve
    shifts, ordered = [], []

    def check_solve(matrix, source):
        if matrix.dtype.kind == 'c':
            assert isinstance(matrix, cp.ndarray) and isinstance(source, cp.ndarray)
            assert matrix.shape[-1] == ref.metadata['singles']
            assert source.shape == (*matrix.shape[:2], 12)
            shifts.append(len(matrix))
        return solve(matrix, source)

    def check_pair(left, right, t, s, xp):
        assert xp is cp and isinstance(right.double[1], cp.ndarray)
        rows = pair(left, right, t, s, xp)
        assert all(isinstance(x, cp.ndarray) for x in rows)
        ordered.append(True)
        return rows

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU reference or intermediate eigensolver')

    monkeypatch.setattr(tp.esa, '_pair', check_pair)
    monkeypatch.setattr(cp.linalg, 'solve', check_solve)
    monkeypatch.setattr(adc_ee, '_RADC', forbidden)
    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    r = tp.analyze(a, block_size=1, batch_size=3)
    assert shifts == [3, 1] and len(ordered) == 48
    assert r.backend == 'gpu' and r.metadata['fitted'] is fit
    assert np.array_equal(before, a.U)
    assert bench._signed((ref.electric, ref.magnetic, ref.quadrupole),
                         (r.electric, r.magnetic, r.quadrupole)) < 1.e-9
    assert_allclose(r.rotatory_strength, ref.rotatory_strength, atol=1.e-8)
    shifted = tp.analyze(a, origin=[8.1, -.7, 1.3])
    assert_allclose(shifted.terms, ref.terms, atol=1.e-8)
    with pytest.raises(MemoryError, match='workspace'):
        tp.analyze(a, max_memory=1.e-6)


def test_device_multiplet_and_residual():
    a = adc_ee.solve(bench.ap.molecule('lih')[0], 2, gpu=True)
    r = tp.analyze(a, [1, 2])
    assert r.groups == ((1, 2),) and r.metadata['shifts'] == 1
    b = copy(a)
    b._adc_es = copy(a._adc_es)
    b.U = b._adc_es.U = a.U.copy()
    b.U[:, 1:] = a.U[:, 1:] @ np.array([[.8, -.6], [.6, .8]])
    t = tp.analyze(b, [2, 1])
    assert_allclose(t.parallel, r.parallel, atol=1.e-8)
    assert_allclose(t.terms, r.terms, atol=1.e-8)
    b.U[:, [0, 1]] = b.U[:, [1, 0]]
    with pytest.raises(ValueError, match='final-state residual'):
        tp.analyze(b)
