"""CUDA shifted systems and device contractions of the RIXS polarization matrix."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.radc_triplet import reference
from electrolites import adc_cvs_resolvent as cvs, adc_ee
from electrolites import adc_rixs_final_resolvent as response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name,frozen,core,both,fit,emission', [
    ('water', (), (0,), False, False, False), ('water', (), (0,), True, True, True),
    ('water', (0, 6), (1, 3), False, True, False),
    ('water', (0, 6), (1, 3), True, False, True),
    ('lih', (), (0,), True, True, False), ('hydrogen', (), (0,), True, False, True)])
def test_device_solves(name, frozen, core, both, fit, emission, monkeypatch):
    mf = reference(name)
    start = 33. if frozen else dict(water=540., hydrogen=26., lih=55.)[name]
    x = start+np.array([0., 1., 4.])
    y = np.array([0., 5., 7., 13., 16.])
    axis = dict(emission_ev=start-y) if emission else dict(loss_ev=y)
    opts = dict(core_orbitals=core, frozen=frozen, gamma_ev=.3, fwhm_ev=.27,
                auxbasis='cc-pvdz-ri' if fit else None, include_double_core=both, **axis)
    cpu = response.run(mf, x, **opts)
    original = cp.linalg.solve
    solves = []

    def solve(matrix, rhs):
        if matrix.dtype.kind == 'c':
            assert isinstance(matrix, cp.ndarray) and isinstance(rhs, cp.ndarray)
            solves.append((matrix.shape, rhs.shape[-1]))
        return original(matrix, rhs)

    def prohibited(*args, **kwargs):
        raise AssertionError('unexpected host transform or ADC eigensolver')

    monkeypatch.setattr(adc_ee, 'solve', prohibited)
    monkeypatch.setattr(adc_ee, '_eigenpairs', prohibited)
    monkeypatch.setattr(cvs.cv, '_integrals', prohibited)
    monkeypatch.setattr(cp.linalg, 'solve', solve)
    gpu = response.run(mf, x, gpu=True, block_size=1, incident_block_size=2,
                       frequency_block_size=3, **opts)
    assert gpu.backend == 'gpu'
    nc, nf = (gpu.metadata[key] for key in ('core_singles', 'final_singles'))
    expected = [((len(x), nc, nc), 3)]
    if nf:
        batches = [1, 1, 1] if emission else [2, 1]
        expected += [((count, nf, nf), 9*ib) for ib in batches for count in (3, 2)]
    assert solves == expected
    assert max(gpu.core_residual.max(), gpu.final_residual.max()) < 1.e-11
    for field in ('density', 'zeroth_moment', 'first_moment_ev', 'elastic_tensor'):
        ref = getattr(cpu, field)
        assert_allclose(getattr(gpu, field), ref, atol=max(1.e-15, abs(ref).max()*1.e-9),
                        rtol=1.e-8)
    assert_allclose(gpu.xas(), cpu.xas(), rtol=1.e-9, atol=1.e-13)
    pol = np.array([[1., 1j, 2.], [2j, 1., -1.]])/np.sqrt(6.)
    for analyzer in ({}, dict(polarization=pol, elastic=True),
                     dict(polarization=pol, orientational_average=True), dict(angle_deg=28.)):
        ref = cpu.spectrum(**analyzer)['total']
        val = gpu.spectrum(**analyzer)
        assert val['backend'] == 'gpu'
        assert_allclose(val['total'], ref, atol=max(1.e-25, ref.max()*1.e-9), rtol=1.e-8)
        host = gpu.spectrum(device='cpu', **analyzer)
        assert_allclose(val['total'], host['total'], atol=1.e-25, rtol=1.e-9)
