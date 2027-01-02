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


@pytest.mark.parametrize("term", ["coherent", "incoherent", "quadratic"])
def test_quadratic_vertices(term):
    rng = np.random.default_rng(17002)
    m, n = 12, 4

    def hermitian(shape):
        z = rng.normal(size=shape) + 1j*rng.normal(size=shape)
        return z+z.conj().swapaxes(-2, -1)

    v = .03*hermitian((m, n, n))
    w = .0005*hermitian((m, m, n, n))
    model = mr.SpinPhononModel([0., 0., 7., 7.], np.arange(m)*2+3., v,
                                quadratic_cm=w+w.swapaxes(0, 1))
    grid = mr.RamanGrid(0., 55., 139, vertices=term)
    gpu = replace(grid, backend="gpu")
    opts = dict(shape="damped", fwhm=np.linspace(2., 7., m))
    cpu_rates = model.sweep([2., 25., 300.], raman=grid, **opts)
    gpu_rates = model.sweep([2., 25., 300.], raman=gpu, **opts)
    for a, b in zip(cpu_rates, gpu_rates):
        assert_allclose(a.two_phonon.generator, b.two_phonon.generator, rtol=3.e-12)
        assert_allclose(a.raman_pairs(0, 2), b.raman_pairs(0, 2), rtol=3.e-12)
    ref = model.secular(25., raman=grid, **opts)
    test = model.secular(25., raman=gpu, **opts)
    assert_allclose(test.dissipator, ref.dissipator, rtol=1.e-11, atol=2.e-5)


def test_hysteresis_with_device_raman_quadrature():
    from benchmarks.magrelax_hysteresis import iron

    a, x, signal, ref = iron(16, 200)
    b, y, device_signal, device_ref = iron(16, 200, backend='gpu')
    assert_allclose(b.generator, a.generator, rtol=2.e-12)
    assert_allclose(y.populations, x.populations, atol=2.e-13, rtol=0.)
    assert_allclose(y.heat_cm, x.heat_cm, atol=2.e-13, rtol=0.)
    assert_allclose(y.work_cm, x.work_cm, atol=2.e-13, rtol=0.)
    assert_allclose(device_signal, signal, rtol=2.e-12)
    assert_allclose(device_ref, ref, rtol=2.e-12)


def test_bottleneck_with_device_raman_quadrature():
    from benchmarks.magrelax_phonon_bottleneck import iron

    a, x, cpu = iron()
    b, y, device = iron(backend='gpu')
    assert_allclose(b.two_phonon.generator, a.two_phonon.generator, rtol=2.e-12)
    assert_allclose(x.linearized().rates, y.linearized().rates, rtol=2.e-12)
    assert_allclose(device.populations, cpu.populations, atol=2.e-12, rtol=0.)
    assert_allclose(device.occupations, cpu.occupations, atol=1.e-10, rtol=0.)
    assert_allclose(device.heat_cm, cpu.heat_cm, atol=2.e-12, rtol=0.)
