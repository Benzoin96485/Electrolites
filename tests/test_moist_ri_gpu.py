"""CuPy RI factorizations, exact exchange forces and seeded ORCA controls."""
import numpy as np
import pytest

from electrolites import moist
from electrolites._population import host
from test_moist_ri import ref, relaxed, system
from test_moist_ri_orca import check_case

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


def test_conversion():
    case = ref.CASES['cpcm']
    g = ref.reference(case)
    cpu = moist.attach(g, esp='ri', **ref.settings(case))
    gpu = cpu.to_gpu()
    assert gpu.with_solvent._xp is cp
    for obj in (gpu, gpu.to_cpu()):
        assert obj.with_solvent.settings() == cpu.with_solvent.settings()
        assert obj.only_dfj and obj.with_df.auxbasis == ref.AUX


@pytest.mark.parametrize('name', ['cpcm', 'iefpcm-iswig', 'ssvpe', 'nh2'])
def test_variational(name):
    case = ref.CASES[name]
    _, dm = system(name)
    s = moist.attach(ref.reference(case, True), esp='ri', **ref.settings(case)).with_solvent
    c = moist.attach(ref.reference(case), esp='ri', **ref.settings(case)).with_solvent
    e, f = s.kernel(cp.asarray(dm))
    e0, f0 = c.kernel(dm)
    assert isinstance(f, cp.ndarray)
    assert isinstance(s._ri_fit.ao, cp.ndarray)
    assert isinstance(s._ri_fit.points, cp.ndarray)
    assert abs(e-e0) < 1.e-10
    np.testing.assert_allclose(host(f), f0, atol=1.e-10, rtol=0.)
    batch = np.random.default_rng(89).normal(size=(3, *dm.shape[-2:]))
    dv = s._B_dot_x(cp.asarray(batch))
    assert isinstance(dv, cp.ndarray)
    np.testing.assert_allclose(host(dv), c._B_dot_x(batch), rtol=0., atol=1.e-9)
    np.testing.assert_allclose(s.grad(cp.asarray(dm)), c.grad(dm), rtol=0., atol=1.e-9)


@pytest.mark.parametrize('name,load', [('cpcm', False), ('nh2', False), ('iefpcm', True)])
def test_total_gradient(name, load):
    gpu = relaxed(name, gpu=True, load=load)
    cpu = relaxed(name, load=load)
    assert abs(gpu.e_tot-cpu.e_tot) < 1.e-9
    exact = cpu.nuc_grad_method().kernel()
    for _ in range(2):
        g = gpu.nuc_grad_method().kernel()
        np.testing.assert_allclose(host(g), exact, rtol=0., atol=2.e-8)


@pytest.mark.parametrize('name', ['cpcm', 'nh2', 'iefpcm-iswig', 'ssvpe', 'lpb', 'veryfast'])
def test_report(name):
    check_case(name, 'increment', gpu=True)


@pytest.mark.parametrize('mode', ['exact', 'reset'])
def test_full_rebuild(mode):
    check_case('cpcm', mode, gpu=True)


@pytest.mark.parametrize('name', ['cpcm', 'nh2'])
def test_hybrid(name):
    from test_moist_ri import kohn_sham
    cpu, gpu = kohn_sham(name), kohn_sham(name, gpu=True)
    assert abs(cpu.e_tot-gpu.e_tot) < 1.e-8

    def gradient(obj):
        grad = obj.nuc_grad_method()
        grad.grid_response = True
        return host(grad.kernel())

    np.testing.assert_allclose(gradient(gpu), gradient(cpu), atol=3.e-7, rtol=0.)
