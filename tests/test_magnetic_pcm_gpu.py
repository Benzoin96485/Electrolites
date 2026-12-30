"""A100 checks against the same PCM Hamiltonian and CPU response."""

import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import td_point_potential
from electrolites.magnetizability import magnetizability

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('spin, xc, point', [
    (0, None, False), (1, None, True), (0, 'camb3lyp', True), (1, 'pbe0', False),
    (0, 'tpssh', False), (1, 'tpss', True)])
def test_backend(spin, xc, point):
    mol = gto.M(atom='O .2 .1 .3; H .02 -.2 1.2; H .1 1.1 .1', charge=spin,
                basis='6-31g', spin=spin, verbose=0)
    if not xc:
        base = mol.UHF() if spin else scf.RHF(mol)
    else:
        base = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        base.grids.level = 3

    def wet(mf):
        if point:
            return td_point_potential.attach(mf, eps=10., lebedev_order=11)
        obj = mf.PCM()
        obj.with_solvent.set(eps=10., lebedev_order=11)
        return obj

    cpu, gpu = wet(base), wet(base.to_gpu())
    cpu.run(conv_tol=1e-12, conv_tol_grad=1e-7)
    gpu.run(conv_tol=1e-12, conv_tol_grad=1e-7, dm0=cp.asarray(cpu.make_rdm1()))
    a, b = magnetizability(cpu), magnetizability(gpu)
    assert b['backend'] == 'gpu' and b['magnetic_residual'] < 1e-8
    for key in ('total', 'explicit', 'response', 'diamagnetic'):
        np.testing.assert_allclose(a[key], b[key], atol=2.e-5 if xc else 5.e-7, rtol=0.)
