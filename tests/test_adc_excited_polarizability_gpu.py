"""GPU electric vertices and constrained complex excited-state equations."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_excited_polarizability as bench, adc_polarizability as ap
from electrolites import adc_ee, adc_excited_polarizability as ep

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', bench.tpa.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_device_fields(name, fit):
    row = bench.determinants(name, fit, gpu=True)
    assert row['scaled'] < 1.e-9 and row['stark'] < 1.e-8
    assert max(row['overlap'], row['residual']) < 1.e-10


def test_device_border_and_poles(monkeypatch):
    mf = ap.molecule('water')[0]
    kwargs = dict(indices=[12, 49, 0], freq=[0., .071+.002j, .071+.002j], block_size=1)
    cpu = adc_ee.solve(mf, 65)
    ref = ep.analyze(cpu, **kwargs)
    a = adc_ee.solve(mf, 65, gpu=True)
    before = a.U.copy()
    calls = []
    solve = cp.linalg.solve
    apply = ep._adc_ee_dipole.Operator.apply

    def check_solve(matrix, rhs):
        assert isinstance(matrix, cp.ndarray) and isinstance(rhs, cp.ndarray)
        calls.append((matrix.shape[0], rhs.shape[1], matrix.dtype.kind))
        return solve(matrix, rhs)

    def check_apply(self, columns):
        assert self.xp is cp and isinstance(columns, cp.ndarray)
        result = apply(self, columns)
        assert isinstance(result, cp.ndarray)
        return result

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host fallback or intermediate eigensolve')

    monkeypatch.setattr(cp.linalg, 'solve', check_solve)
    monkeypatch.setattr(ep._adc_ee_dipole.Operator, 'apply', check_apply)
    monkeypatch.setattr(adc_ee, '_RADC', forbidden)
    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    r = ep.analyze(a, **kwargs)
    assert r.backend == 'gpu' and np.array_equal(a.U, before)
    # Root 49 has a partner only 1.33e-6 Eh away. Check its sensitivity
    # separately, then hold the input eigenpairs fixed across devices.
    assert 1.e-6 < a.E[49]-a.E[48] < 2.e-6
    for key in ('positive', 'negative', 'ground', 'tensor', 'isotropic'):
        x, y = getattr(r, key), getattr(ref, key)
        assert_allclose(x[:, [0, 2]], y[:, [0, 2]], atol=1.e-9, rtol=1.e-10)
        assert_allclose(x[:, 1], y[:, 1], atol=1.e-7, rtol=1.e-10)
    assert np.array_equal(r.retained_doubles, ref.retained_doubles)
    assert len(calls) == 9 and sum(row[-1] == 'c' for row in calls) == 6
    assert max(row[0] for row in calls) == r.metadata['singles']+1+r.retained_doubles.max()
    same = copy(a)
    same._adc_es = copy(a._adc_es)
    same.U = same._adc_es.U = cpu.U.copy()
    same.E = same._adc_es.E = cpu.E.copy()
    common = ep.analyze(same, **kwargs)
    for key in ('positive', 'negative', 'ground', 'tensor'):
        assert_allclose(getattr(common, key), getattr(ref, key), atol=1.e-9, rtol=1.e-10)
    with pytest.raises(ValueError, match='projected ADC pole'):
        ep.analyze(a, [0], freq=a.E[1]-a.E[0])
    with pytest.raises(MemoryError, match='workspace'):
        ep.analyze(a, max_memory=.0001)


def test_multiplet_factorization(monkeypatch):
    a = adc_ee.solve(ap.molecule('lih')[0], 2, gpu=True)
    calls = []
    solve = cp.linalg.solve

    def check(matrix, rhs):
        calls.append((matrix.shape, rhs.shape))
        return solve(matrix, rhs)

    monkeypatch.setattr(cp.linalg, 'solve', check)
    r = ep.analyze(a, [1, 2], freq=[0., .1+.01j])
    n = r.metadata['singles']+2
    assert calls == [((n, n), (n, 6))]*3
    assert r.groups == ((1, 2),)
    assert_allclose(r.isotropic[0], -19.70555535, atol=1.e-7)
