"""CuPy spectral quadrature and GPU CASCI/SOMF displacements."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.magrelax import FIELD, molecule
from electrolites import magrelax as mr

cp = pytest.importorskip("cupy")
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("GPU required", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("GPU required", allow_module_level=True)


@pytest.mark.parametrize("nmode,shape,scheme", [
    (4, "lorentzian", "symmetric"), (39, "damped", "symmetric"), (16, "lorentzian", "orca")
])
def test_quadrature(nmode, shape, scheme):
    rng = np.random.default_rng(841)
    v = rng.normal(size=(nmode, 4, 4)) + 1j*rng.normal(size=(nmode, 4, 4))
    model = mr.SpinPhononModel([0, 9, 26, 26], 1+np.arange(nmode)*1.5,
                               .04*(v+v.conj().swapaxes(-1, -2)))
    grid = mr.RamanGrid(.5, 100, 603, scheme=scheme)
    gpu = replace(grid, backend="gpu")
    opts = dict(shape=shape, fwhm=np.linspace(4., 8., nmode))
    cpu_rates = model.sweep([1., 30., 200.], raman=grid, **opts)
    gpu_rates = model.sweep([1., 30., 200.], raman=gpu, **opts)
    for a, b in zip(cpu_rates, gpu_rates):
        assert_allclose(a.two_phonon.generator, b.two_phonon.generator, rtol=1e-12)
        assert_allclose(a.total.rates, b.total.rates, rtol=1e-12)
    assert_allclose(cpu_rates[1].raman_pairs(), gpu_rates[1].raman_pairs(), rtol=1e-12)
    if scheme == "symmetric":
        cpu_q = model.secular(13., raman=grid, **opts)
        gpu_q = model.secular(13., raman=gpu, **opts)
        assert_allclose(cpu_q.dissipator, gpu_q.dissipator, rtol=1e-11, atol=1e-5)


@pytest.mark.parametrize("name,nlevels", [("O2", 3), ("NH2", 2)])
def test_displaced_casci(name, nlevels):
    models = []
    for device in ("cpu", "gpu"):
        ref, h, solve = molecule(name, device)
        assert ref.metadata["backend"] == ref.metadata["somf_device"] == device
        x = mr.qdpt_derivatives(ref, h, solve, levels=nlevels, modes=[0], step=.02)
        assert x.overlaps.min() > .9999
        models.append(x.model)
    a, b = [m.rates(20, field=FIELD, min_gap=.001) for m in models]
    assert_allclose(a.total.energies_cm, b.total.energies_cm, atol=1e-8)
    assert_allclose(np.abs(a.coupling_cm), np.abs(b.coupling_cm), atol=5e-8)
    assert_allclose(a.total.rates, b.total.rates, rtol=1e-5)
    assert_allclose(a.magnetic_correlation().integral_time,
                    b.magnetic_correlation().integral_time, rtol=1e-5)
