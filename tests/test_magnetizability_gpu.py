"""CPU and GPU references give the same magnetic and rotational tensors."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

import electrolites
from electrolites import magnetizability as mag

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

ATOM = 'O 0 0 -.725; O 0 0 .725; H .96 0 -.9'


@pytest.mark.parametrize('xc, charge', [
    (None, -1), ('pbe', -1), ('camb3lyp', -1), (None, 0), ('pbe0', 0), ('hse06', 0)])
def test_backend(xc, charge):
    electrolites.enable('vibrations')
    mol = gto.M(atom=ATOM, basis='def2-svp', charge=charge, spin=charge+1, verbose=0)
    mf = (scf.UHF if mol.spin else scf.RHF)(mol) if xc is None else (
        dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
    cpu = mf.copy().run(conv_tol=1e-12, conv_tol_grad=1e-7)
    gpu = mf.to_gpu()
    gpu.conv_tol, gpu.conv_tol_grad = 1e-12, 1e-7
    gpu.kernel(cp.asarray(cpu.make_rdm1()))
    a, b = mag.magnetizability(cpu), mag.magnetizability(gpu)
    assert b['backend'] == 'gpu' and b['magnetic_residual'] < 1e-8
    np.testing.assert_allclose(b['total'], a['total'], atol=2e-5)
    a, b = mag.spin_rotation(cpu), mag.spin_rotation(gpu)
    np.testing.assert_allclose(b['shielding'], a['shielding'], atol=2e-2)
    np.testing.assert_allclose(b['total'], a['total'], rtol=1e-4, atol=2e-2)


def test_meta_gga_needs_cpu():
    mol = gto.M(atom='H 0 0 0; F 0 0 .9', basis='sto-3g', verbose=0)
    mf = dft.RKS(mol, xc='tpss').to_gpu().run()
    with pytest.raises(NotImplementedError, match='CPU'):
        mag.magnetizability(mf)
