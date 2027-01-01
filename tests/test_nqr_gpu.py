"""Compare powder lines and wavefunction properties on host and device."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import nqr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('b', [0., .00088, -.21])
def test_batched_diagonalization_and_spectrum(b):
    site = nqr.Nucleus.principal(2.5, -3.5, 16.2, .34, shielding_ppm=[3., 61., -25.])
    kw = dict(order=28, polarization=[.6j, 0., .8], temperature_k=.1)
    cpu, gpu = [site.powder(b, backend=backend, **kw) for backend in ('cpu', 'gpu')]
    assert cpu.strength.sum() == pytest.approx(gpu.strength.sum(), rel=2.e-11)
    f = np.linspace(.5, 8., 201)
    np.testing.assert_allclose(cpu.curve(f, fwhm_mhz=.02), gpu.curve(f, fwhm_mhz=.02),
                               rtol=1.e-9, atol=1.e-11)


def test_device_efg_and_giao():
    pytest.importorskip('gpu4pyscf')
    mol = gto.M(atom='N 0 0 0; O 1.065 0 .586; O -1.065 0 .586',
                basis='def2-svp', charge=-1, verbose=0)
    a = scf.RHF(mol).run(conv_tol=1.e-12)
    cpu, gpu = [nqr.Nucleus.from_scf(ref, 0, shielding=True) for ref in (a, a.to_gpu())]
    np.testing.assert_allclose(cpu.q_mhz, gpu.q_mhz, atol=5.e-8)
    np.testing.assert_allclose(cpu.shielding_ppm, gpu.shielding_ppm, atol=2.e-5)
    p = [obj.powder(temperature_k=298.).frequency_mhz for obj in (cpu, gpu)]
    np.testing.assert_allclose(*p, atol=2.e-7)
