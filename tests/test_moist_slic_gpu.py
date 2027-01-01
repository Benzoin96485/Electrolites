"""GPU nonlinear solves, continuation settings and native parameter derivatives."""
import numpy as np
import pytest
from pyscf import scf

from benchmarks import moist_slic_orca as ref
from electrolites import moist, moist_slic
from test_moist_slic import water
from test_moist_slic_orca import verify_ion, verify_parameters

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('explicit', [False, True])
def test_conversion_and_matrix_free(explicit):
    mol = water()
    params = {**moist.SLIC_WATER}
    if explicit:
        params['mu'] = -.2
    opts = dict(slic=params, lebedev_order=11, newton_tol=1.e-12, newton_maxiter=25)
    ref_cpu = moist.attach(scf.RHF(mol), 'SLIC', 20., **opts)
    mf = moist.attach(scf.RHF(mol), 'SLIC', 20., solver='iterative', storage='matrix_free',
                      solver_tol=1.e-12, **opts)
    device = mf.to_gpu()
    assert device.with_solvent._xp is cp
    for obj in (device, device.to_cpu()):
        assert obj.with_solvent.settings() == mf.with_solvent.settings()
    device.direct_scf = False
    for obj in (ref_cpu, device):
        obj.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        assert obj.converged and obj.with_solvent.solver_info['newton']['converged']
    assert abs(device.e_tot-ref_cpu.e_tot) < 1.e-9
    values = moist_slic.parameter_derivatives(device)
    cpu = moist_slic.parameter_derivatives(ref_cpu)
    assert values.keys() == cpu.keys() and ('mu' in values) == explicit
    np.testing.assert_allclose(list(values.values()), list(cpu.values()), atol=2.e-9, rtol=0.)


@pytest.mark.parametrize('name', list(ref.CASES))
def test_self_consistent_ions(name):
    verify_ion(name, gpu=True)


@pytest.mark.parametrize('name', ['implicit', 'explicit'])
def test_parameter_scan(name):
    verify_parameters(name, gpu=True)
