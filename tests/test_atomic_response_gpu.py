"""Check the device orbital response and atomic integrations separately."""
import numpy as np
import pytest

import electrolites
from benchmarks.atomic_properties import converge, molecule
from benchmarks.atomic_response import errors

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['water', 'nh2'])
def test_gpu_against_host_and_orca(name):
    electrolites.enable('atomic_response')
    from electrolites import atomic_response
    mf = converge(molecule(name))
    host = atomic_response.analyze(mf, level=5)
    gpu = atomic_response.analyze(mf.to_gpu(), level=5)
    assert gpu['backend'] == 'gpu'
    for key in ('charges', 'dipole', 'quadrupole', 'charge_response',
                'polarizability', 'analytic', 'isotropic'):
        np.testing.assert_allclose(gpu[key], host[key], atol=2e-8, rtol=0, err_msg=key)
    assert max(errors(name, gpu).values()) < 2e-5


@pytest.mark.parametrize('name', ['water', 'nh2'])
def test_gpu_ks_response(name):
    from gpu4pyscf import dft
    from electrolites import atomic_response, polar_gpu
    mol = molecule(name)
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='pbe')
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    result = atomic_response.analyze(mf)
    np.testing.assert_allclose(result['analytic'], polar_gpu.polarizability(mf),
                               atol=1e-7, rtol=0)
    assert abs(result['quadrature_error']).max() < 2e-4


@pytest.mark.parametrize('name,z', [('water', .08), ('nh2', .08j)])
def test_dynamic_atomic_gpu(name, z):
    from electrolites import atomic_response

    mf = converge(molecule(name))
    cpu = atomic_response.analyze(mf, level=3, freq=z)
    gpu = atomic_response.analyze(mf.to_gpu(), level=3, freq=z)
    assert gpu['backend'] == 'gpu' and gpu['residual'] < 1.e-8
    for key in ('charge_response', 'polarizability', 'quadrupole_response',
                'analytic_quadrupole_response', 'quadrupole_error'):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=4.e-8, rtol=0)
