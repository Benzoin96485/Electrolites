"""CUDA singlet Schur systems, dipole operators and coherent maps."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.adc_cvs_resolvent import _tensor_error
from benchmarks.radc_triplet import reference
from electrolites import adc_cvs_resolvent as response
from electrolites import adc_ee

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('frozen,core,both,fit', [
    ((), (0,), False, False), ((), (0,), True, True),
    ((0, 6), (1, 2), False, True), ((0, 6), (1, 2), True, False)])
def test_device_systems(frozen, core, both, fit, monkeypatch):
    mf = reference()
    x = np.linspace(540., 549., 7) if not frozen else np.linspace(32., 45., 7)
    opts = dict(frozen=frozen, core_orbitals=core, include_double_core=both,
                auxbasis='cc-pvdz-ri' if fit else None, gamma_ev=.37)
    cpu = response.run(mf, x, nvalence=2, **opts)
    solved = []
    original = cp.linalg.solve

    def solve(matrix, rhs):
        if matrix.dtype.kind == 'c':
            assert isinstance(matrix, cp.ndarray) and isinstance(rhs, cp.ndarray)
            solved.append(matrix.shape)
        return original(matrix, rhs)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU projection or integral transform')

    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    monkeypatch.setattr(response.cv, '_integrals', forbidden)
    monkeypatch.setattr(cp.linalg, 'solve', solve)
    gpu = response.run(mf, x, gpu=True, nvalence=2, block_size=1, **opts)
    elastic = response.run(mf, x, gpu=True, **opts)
    n = cpu.metadata['singles']
    assert solved == [(len(x), n, n)]*2
    assert gpu.backend == 'gpu'
    assert gpu.residual.max() < 1.e-12
    assert_allclose(gpu.final_ev, cpu.final_ev, rtol=0., atol=1.e-8)
    _tensor_error(gpu.tensor, cpu.tensor)
    assert_allclose(gpu.xas(), cpu.xas(), rtol=1.e-8, atol=1.e-12)
    assert_allclose(elastic.tensor, gpu.tensor[:, :1], rtol=1.e-10, atol=1.e-11)
    for axes in (dict(emission_ev=x-10., angle_deg=15.),
                 dict(loss_ev=np.linspace(0., 20., 128), elastic=True),
                 dict(loss_ev=[10., 11.], polarization=([1., 0., 0.], [0., 1., 0.]))):
        expected = cpu.spectrum(fwhm_ev=.24, **axes)
        actual = gpu.spectrum(fwhm_ev=.24, block_size=1, **axes)
        assert actual['backend'] == 'gpu'
        assert_allclose(actual['total'], expected['total'],
                        atol=max(1.e-26, expected['total'].max()*1.e-8), rtol=1.e-7)
        host = gpu.spectrum(fwhm_ev=.24, device='cpu', **axes)
        assert_allclose(actual['total'], host['total'], atol=1.e-26, rtol=1.e-10)
