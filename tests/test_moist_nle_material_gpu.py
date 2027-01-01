"""GPU nonlocal dielectric controls and ORCA 7 native comparisons."""
import pytest

from benchmarks import moist_nle_material_orca as ref
from electrolites import moist_nle
from test_moist_nle_material import ionic_case
from test_moist_nle_material_orca import verify_parameters, verify_table

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('source', ['mixed', 'potential'])
def test_gpu_material_derivatives(source):
    mf = ionic_case(source, refractive_index=1.4, solver='iterative', storage='matrix_free',
                    solver_tol=1.e-12, solver_block_size=64)
    device = mf.to_gpu()
    assert device.with_solvent._xp is cp
    for obj in (device, device.to_cpu()):
        assert obj.with_solvent.settings() == mf.with_solvent.settings()
    device.direct_scf = False
    device.run(conv_tol=1.e-14, conv_tol_grad=1.e-10)
    cpu = ionic_case(source, eps_inf=1.4**2).run(conv_tol=1.e-14, conv_tol_grad=1.e-10)
    assert cpu.converged and device.converged
    assert abs(cpu.e_tot-device.e_tot) < 1.e-10
    a, b = map(moist_nle.parameter_derivatives, (cpu, device))
    for key in a:
        assert abs(a[key]-b[key]) < 2.e-10
    assert abs(2.8*b['eps_inf']-b['refractive_index']) < 1.e-14


@pytest.mark.parametrize('name', list(ref.SCAN))
def test_gpu_parameter_scan(name):
    verify_parameters(name, gpu=True)


@pytest.mark.parametrize('name', [f'{ion}/{mode}' for ion in ref.IONS for mode in ('fixed', 'ief')])
def test_gpu_ions(name):
    verify_table(name, gpu=True)
