"""Device-resident complex linear solves and excited-state projections."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_df, adc_light_scattering as bench, adc_polarizability as ref
from electrolites import adc_ee, adc_light_scattering as light

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', bench.tpa.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_device_explicit(name, fit):
    row = bench.determinants(name, fit, gpu=True)
    assert row['error'] < 1.e-8 and row['residual'] < 1.e-10


@pytest.mark.parametrize('fit', [False, True])
def test_solve_and_crossed_projection(fit, monkeypatch):
    mf, _ = ref.molecule('water')
    basis = adc_df.RI if fit else None
    x = np.array([32., 1., 32.])
    opts = dict(gamma_ev=.44, block_size=1, batch_size=2)
    reference = light.analyze(adc_ee.solve(mf, 3, auxbasis=basis), x, **opts)
    adc = adc_ee.solve(mf, 3, auxbasis=basis, gpu=True)
    before = adc.U.copy()
    pair, solve = light.tpa.esa._pair, cp.linalg.solve
    shifts, projected = [], []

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
        projected.append(True)
        return rows

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU reference or intermediate eigensolver')

    monkeypatch.setattr(light.tpa.esa, '_pair', check_pair)
    monkeypatch.setattr(cp.linalg, 'solve', check_solve)
    monkeypatch.setattr(adc_ee, '_RADC', forbidden)
    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    r = light.analyze(adc, x, **opts)
    assert shifts == [2, 2, 2, 1] and r.metadata['shifts'] == 7
    assert len(projected) == 18 and r.metadata['fitted'] is fit
    assert r.backend == 'gpu' and r.final_residual.max() < 1.e-9
    assert np.array_equal(adc.U, before)
    assert bench._distance(r, reference.forward, reference.reverse) < 1.e-8
    assert_allclose(r.lines(elastic=True)['grouped'], reference.lines(elastic=True)['grouped'],
                    atol=1.e-19)
    p = (np.array([1., 1j, 0.])/np.sqrt(2.), np.array([0., 1., 0.]))
    for kw in (dict(angle_deg=20.), dict(polarization=p),
               dict(polarization=p, orientational_average=True)):
        a = r.spectrum([0., 15., 18.], fwhm_ev=.2, elastic=True, **kw)
        b = reference.spectrum([0., 15., 18.], fwhm_ev=.2, elastic=True, **kw)
        assert a['backend'] == 'gpu'
        assert_allclose(a['total'], b['total'], atol=1.e-19)
    shifts.clear()
    projected.clear()
    t = light.rayleigh(mf, x, auxbasis=basis, gpu=True, **opts)
    assert t.backend == 'gpu' and shifts == [2, 2] and not projected
    assert_allclose(t.tensor, r.tensor[:, :1], atol=1.e-11)
    assert_allclose(t.lines()['cross_section'], r.lines(elastic=True)['cross_section'][:, :1])
    with pytest.raises(MemoryError, match='workspace'):
        light.analyze(adc, x, max_memory=1.e-6, **opts)
