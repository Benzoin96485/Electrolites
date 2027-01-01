"""Device constrained solves and orbital Zeeman signs."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_mcd_b as bench, adc_polarizability as ap
from electrolites import adc_ee, adc_mcd_b as mcd

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', bench.tpa.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_explicit_sources(name, fit):
    r = bench.determinants(name, fit, gpu=True)
    assert r['overlap'] < 1.e-9 and r['finite'] < 1.e-8


def test_device_bordered_response(monkeypatch):
    mf, _ = ap.molecule('water')
    cpu = adc_ee.solve(mf, 65)
    gpu = adc_ee.solve(mf, 65, gpu=True)
    indices = [4, 0, 31, 46, 48]
    ref = mcd.analyze(cpu, indices)
    seen = []
    orig = cp.linalg.solve

    def check(matrix, rhs):
        assert isinstance(matrix, cp.ndarray) and isinstance(rhs, cp.ndarray)
        if rhs.shape[-1] == 3:
            seen.append(matrix.shape[-1])
        return orig(matrix, rhs)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU source or intermediate diagonalization')

    monkeypatch.setattr(cp.linalg, 'solve', check)
    monkeypatch.setattr(adc_ee, '_RADC', forbidden)
    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    actual = mcd.analyze(gpu, indices, batch_size=2, block_size=1)
    n = actual.metadata['singles']
    assert seen == [n]+(n+1+actual.retained_doubles).tolist()
    assert max(seen) > n+1
    assert actual.backend == 'gpu'
    for key in ('b_term', 'ground_mixing', 'excited_mixing', 'f_length', 'energy'):
        assert_allclose(getattr(actual, key), getattr(ref, key), atol=2.e-9, rtol=0.)
    assert actual.projected_residual.max() < 1.e-9
    assert actual.overlap.max() < 1.e-9


def test_complete_spatial_group():
    mf, _ = ap.molecule('lih')
    gpu = adc_ee.solve(mf, 2, gpu=True)
    r = mcd.analyze(gpu)
    assert r.groups == ((0,), (1, 2)) and np.isfinite(r.b_term).all()
    with pytest.raises(ValueError, match='all degenerate'):
        mcd.analyze(gpu, [1])
    with pytest.raises(MemoryError, match='workspace'):
        mcd.analyze(gpu, max_memory=1.e-6)
