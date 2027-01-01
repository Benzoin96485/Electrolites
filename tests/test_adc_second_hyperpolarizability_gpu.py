"""Cubic response, including mixed complex source blocks on CUDA."""
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_df, adc_second_hyperpolarizability as bench
from electrolites import adc_ee, adc_second_hyperpolarizability as hp

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('name', bench.tpa.CASES)
def test_device_three_sums(name, fit):
    row = bench.determinants(name, fit, gpu=True)
    assert row['ordered'] < 1.e-8 and row['field_relative'] < 1.e-7


@pytest.mark.parametrize('fit', [False, True])
def test_device_density_and_elimination(fit, monkeypatch):
    mf, _ = bench.ap.molecule('water')
    freqs = [(0., 0., 0.), (.031+.018j, -.04+.011j, .017-.02j)]
    opts = dict(auxbasis=adc_df.RI if fit else None, block_size=1, batch_size=3)
    ref = hp.run(mf, freqs, **opts)
    op, solve = hp._adc_ee_dipole.Operator, cp.linalg.solve
    apply = op.apply
    shifts, projected = [], []

    def check_solve(matrix, source):
        if matrix.dtype.kind == 'c':
            assert isinstance(matrix, cp.ndarray) and isinstance(source, cp.ndarray)
            assert matrix.shape[-1] == ref.metadata['singles']
            shifts.append((len(matrix), source.shape[-1]))
        return solve(matrix, source)

    def check_operator(operator, columns):
        assert operator.xp is cp and isinstance(columns, cp.ndarray)
        assert isinstance(operator.kt, cp.ndarray)
        result = apply(operator, columns)
        assert result.dtype.kind == 'c' and isinstance(result, cp.ndarray)
        projected.append(result.shape)
        return result

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU reference or ADC eigenvectors')

    monkeypatch.setattr(op, 'apply', check_operator)
    monkeypatch.setattr(cp.linalg, 'solve', check_solve)
    monkeypatch.setattr(adc_ee, '_RADC', forbidden)
    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    r = hp.run(mf, freqs, gpu=True, **opts)
    assert shifts == [(1, 3), (1, 9), (3, 3), (3, 3), (2, 3)]+[(1, 18)]*6
    assert projected == [(3, 3, 110)]*9
    assert r.metadata['solves'] == ((1, 1), (8, 6))
    assert r.backend == 'gpu' and r.metadata['fitted'] is fit
    for key in ('gamma', 'average', 'connected', 'normalization', 'dipole'):
        assert_allclose(getattr(r, key), getattr(ref, key), atol=1.e-9, rtol=0.)
    with pytest.raises(MemoryError, match='workspace'):
        hp.run(mf, freqs, gpu=True, max_memory=.001)
