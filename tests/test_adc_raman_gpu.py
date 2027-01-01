"""Check device ADC slopes, complex analyzers and pole guards."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_df, adc_raman as bench
from electrolites import adc_ee, adc_raman as ra

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('name', ['water', 'frozen', 'h2', 'lih'])
def test_device_displacements(name, fit):
    assert bench.determinants(name, fit, gpu=True)['residual'] < 1.e-9


@pytest.mark.parametrize('fit', [False, True])
def test_device_cross_sections(fit, monkeypatch):
    mf, _ = bench.ap.molecule('water')
    h = mf.Hessian().kernel()
    opts = dict(laser_nm=[488., 633.], convention='midpoint', gamma_ev=.23, indices=[1],
                auxbasis=adc_df.RI if fit else None, batch_size=3, block_size=1)
    ref = ra.run(mf, h, **opts)
    before = mf.mo_coeff.copy()
    solve = cp.linalg.solve
    seen = []

    def check(matrix, source):
        if matrix.dtype.kind == 'c':
            assert isinstance(matrix, cp.ndarray) and isinstance(source, cp.ndarray)
            assert matrix.shape[-1] == ref.metadata['singles'] and source.shape[-1] == 3
            seen.append(len(matrix))
        return solve(matrix, source)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU ADC reference or excited eigenvectors')

    monkeypatch.setattr(adc_ee, '_RADC', forbidden)
    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    monkeypatch.setattr(cp.linalg, 'solve', check)
    r = ra.run(mf, h, gpu=True, **opts)
    assert r.backend == 'gpu' and r.metadata['geometries'] == 5
    assert r.metadata['fitted'] is fit and r.metadata['residual'] < 1.e-9
    assert np.array_equal(mf.mo_coeff, before)
    assert seen == [3, 3, 2]*5
    p = (np.array([1., 1j, 0.])/np.sqrt(2.), np.array([0., 1., 0.]))
    for a, b in [(r.stokes, ref.stokes), (r.anti_stokes, ref.anti_stokes)]:
        assert_allclose(a.derivative, b.derivative, atol=1.e-8, rtol=0.)
        for kw in (dict(angle_deg=90.), dict(polarization=p),
                   dict(polarization=p, orientational_average=True), {}):
            x, y = a.lines(**kw), b.lines(**kw)
            assert x['backend'] == 'gpu' and y['backend'] == 'cpu'
            assert_allclose(x['cross_section'], y['cross_section'], atol=1.e-26, rtol=1.e-7)
            assert_allclose(x['power_cross_section'], y['power_cross_section'],
                            atol=1.e-26, rtol=1.e-7)
    with pytest.raises(MemoryError, match='workspace'):
        ra.run(mf, h, gpu=True, max_memory=.001, **opts)


def test_pole_guard():
    mf, _ = bench.ap.molecule('h2')
    e = adc_ee.solve(mf, 1, gpu=True).E[0]
    laser = 1.e7/((e+.0001)*bench._WN)
    with pytest.raises(ValueError, match='pole crosses'):
        ra.run(mf, laser_nm=laser, step=.03, gpu=True)
