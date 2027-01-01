"""Complete spin-resolved CVS response on CUDA."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.radc_triplet import reference as rhf
from benchmarks.uadc import reference
from benchmarks.uadc_cvs_resolvent import EMPTY, PREFIX, RI, _compare
from electrolites import adc_cvs_resolvent, adc_ee, uadc_cvs_resolvent as response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('core,frozen,both,fit,nv', [
    (PREFIX, EMPTY, False, False, 2), (PREFIX, EMPTY, True, True, 2),
    (((0,), (0, 1)), ((6,), (5,)), False, True, 2),
    (((1, 3), (1,)), ((0, 6), (0, 5, 6)), True, False, 1)])
def test_device_response(core, frozen, both, fit, nv, monkeypatch):
    mf = reference()
    x = np.linspace(397., 413., 9) if not frozen[0] or 0 not in frozen[0] else np.linspace(15., 35., 9)
    opts = dict(gamma_ev=.35, core_orbitals=core, frozen=frozen,
                include_double_core=both, auxbasis=RI if fit else None)
    ref = response.run(mf, x, nvalence=nv, **opts)
    seen = []
    solve = cp.linalg.solve

    def checked(a, b):
        if a.dtype.kind == 'c':
            assert isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray)
            seen.append(b.shape)
        return solve(a, b)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU integral transform or diagonalization')

    monkeypatch.setattr(response.cv, '_integrals', forbidden)
    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    monkeypatch.setattr(cp.linalg, 'solve', checked)
    gpu = response.run(mf, x, gpu=True, nvalence=nv, block_size=1, **opts)
    elastic = response.run(mf, x, gpu=True, **opts)
    assert seen == [(len(x), ref.metadata['singles'], 6)]*2
    assert gpu.backend == 'gpu'
    assert gpu.residual.max() < 1.e-12
    _compare(gpu.spin_tensor, ref.spin_tensor)
    assert_allclose(gpu.final_ev, ref.final_ev, atol=1.e-8, rtol=0.)
    assert_allclose(gpu.spin_xas(), ref.spin_xas(), atol=1.e-11, rtol=1.e-8)
    assert_allclose(elastic.spin_tensor, gpu.spin_tensor[:, :1], atol=1.e-11, rtol=1.e-9)
    for args in (dict(emission_ev=x-5., angle_deg=60.),
                 dict(loss_ev=np.linspace(1., 18., 151), elastic=True)):
        actual = gpu.spectrum(fwhm_ev=.2, block_size=1, **args)
        expected = ref.spectrum(fwhm_ev=.2, **args)
        assert actual['backend'] == 'gpu'
        assert_allclose(actual['total'], expected['total'],
                        rtol=1.e-7, atol=expected['total'].max()*1.e-8)


def test_uhf_rhf_gpu_limit():
    mf = rhf()
    opts = dict(ncvs=1, gamma_ev=.4, gpu=True, auxbasis=RI)
    x = [540., 545., 550.]
    r = adc_cvs_resolvent.run(mf, x, **opts)
    u = response.run(mf.to_uhf(), x, **opts)
    assert_allclose(u.tensor, r.tensor, atol=1.e-10)
    assert_allclose(u.xas(), r.xas(), atol=1.e-11)
