"""Spin-resolved CUDA RIXS. Check device solves and all complex interference terms."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.radc_triplet import reference as rhf
from benchmarks.uadc import reference
from benchmarks.uadc_rixs_final_resolvent import EMPTY, PREFIX, RI
from electrolites import adc_ee, uadc_cvs_resolvent as cvs
from electrolites import uadc_rixs_final_resolvent as response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('core,frozen,both,fit,emission', [
    (PREFIX, EMPTY, False, False, False),
    (PREFIX, EMPTY, True, True, True),
    (((0,), (0, 1)), ((6,), (5,)), True, False, False),
    (((1, 3), (1,)), ((0, 6), (0, 5, 6)), False, True, True),
    (((0,), (0, 1, 2, 3)), EMPTY, False, True, False)])
def test_shifted_systems(core, frozen, both, fit, emission, monkeypatch):
    mf = reference()
    start = 398. if 0 in core[0] else 35.
    x = start+np.array([0., 4., 9.])
    y = np.array([0., 1.7, 5., 10., 15.])
    opts = dict(emission_ev=start-y) if emission else dict(loss_ev=y)
    opts.update(gamma_ev=.35, fwhm_ev=.3, core_orbitals=core, frozen=frozen,
                include_double_core=both, auxbasis=RI if fit else None)
    cpu = response.run(mf, x, incident_block_size=3, **opts)
    original = cp.linalg.solve
    solves = []

    def solve(matrix, rhs):
        if matrix.dtype.kind == 'c':
            assert isinstance(matrix, cp.ndarray) and isinstance(rhs, cp.ndarray)
            solves.append((matrix.shape, rhs.shape[-1]))
        return original(matrix, rhs)

    def prohibited(*args, **kwargs):
        raise AssertionError('unexpected host integral transform or eigenvector solve')

    monkeypatch.setattr(adc_ee, 'solve', prohibited)
    monkeypatch.setattr(adc_ee, '_eigenpairs', prohibited)
    monkeypatch.setattr(cvs.cv, '_integrals', prohibited)
    monkeypatch.setattr(cp.linalg, 'solve', solve)
    gpu = response.run(mf, x, gpu=True, block_size=1, incident_block_size=2,
                       frequency_block_size=3, **opts)
    assert gpu.backend == 'gpu'
    nc, nf = gpu.metadata['core_singles'], gpu.metadata['final_singles']
    groups = [1, 1, 1] if emission else [2, 1]
    expected = [((len(x), nc, nc), 6)]
    expected += [((count, nf, nf), 36*n) for n in groups for count in (3, 2)]
    assert solves == expected
    assert max(gpu.core_residual.max(), gpu.final_residual.max()) < 1.e-11
    keys = ('density', 'zeroth_moment', 'first_moment_ev', 'elastic_tensor')
    for name in keys+tuple('spin_'+k for k in keys):
        ref = getattr(cpu, name)
        assert_allclose(getattr(gpu, name), ref, atol=abs(ref).max()*1.e-8, rtol=1.e-8)
    assert_allclose(gpu.spin_xas(), cpu.spin_xas(), rtol=1.e-8, atol=1.e-13)
    pol = np.array([[1., 1j, 2.], [2j, 1., -1.]])/np.sqrt(6.)
    for analyzer in ({}, dict(polarization=pol, elastic=True), dict(angle_deg=30.),
                     dict(polarization=pol, orientational_average=True)):
        ref = cpu.spin_spectrum(**analyzer)
        out = gpu.spin_spectrum(**analyzer)
        assert out['backend'] == 'gpu'
        host = gpu.spin_spectrum(device='cpu', **analyzer)
        for key in ('total', 'spin', 'diagonal', 'interference'):
            assert_allclose(out[key], ref[key], atol=ref['diagonal'].max()*1.e-8, rtol=1.e-8)
            assert_allclose(out[key], host[key], atol=ref['diagonal'].max()*1.e-12, rtol=1.e-10)


def test_empty_valence():
    h = rhf('hydrogen').to_uhf()
    opts = dict(gamma_ev=.3, fwhm_ev=.2, ncvs=1, include_double_core=True)
    cpu = response.run(h, [25.], [0., 1.], **opts)
    gpu = response.run(h, [25.], [0., 1.], gpu=True, **opts)
    assert not gpu.spin_spectrum()['spin'].any()
    assert_allclose(gpu.spin_spectrum(elastic=True)['spin'],
                    cpu.spin_spectrum(elastic=True)['spin'], rtol=1.e-9, atol=1.e-14)
