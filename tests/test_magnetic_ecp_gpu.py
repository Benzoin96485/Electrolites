"""Full GPU4PySCF reference and response with a molecular scalar ECP."""
import numpy as np
import pytest
from pyscf import dft

from benchmarks import magnetizability_ecp as cases
from electrolites import magnetizability as mag

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('requires a GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires a GPU', allow_module_level=True)


@pytest.mark.parametrize('name, xc', [('hi', None), ('rb2', None), ('rbh', 'pbe0')])
def test_device(name, xc):
    cpu = cases.run(name)
    if xc:
        cpu = dft.RKS(cpu.mol, xc=xc)
        cpu.grids.atom_grid = (50, 194)
        cpu.grids.prune = None
    device = cpu.to_gpu()
    if xc:
        cpu.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    device.run(cp.asarray(cpu.make_rdm1()), conv_tol=1.e-12, conv_tol_grad=1.e-8)
    assert cpu.converged and device.converged
    assert abs(cpu.e_tot-device.e_tot) < 2.e-8
    for path in ('center', 'straight'):
        a = mag.magnetizability(cpu, ecp_path=path)
        b = mag.magnetizability(device, ecp_path=path)
        assert b['backend'] == 'gpu' and b['magnetic_residual'] < 1.e-8
        for key in ('explicit', 'response', 'total'):
            np.testing.assert_allclose(a[key], b[key], atol=2.e-6, rtol=0.)
