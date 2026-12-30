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


@pytest.mark.parametrize('xc, spin', [('tpss', 0), ('tpssh', 1), ('m06l', 1)])
def test_meta_gga_current(xc, spin):
    mol = gto.M(atom='O .17 .11 .15; H 0 .75 .57; H .1 -.73 .58', basis='6-31g',
                charge=spin, spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    mf.grids.level = 3
    cpu = mf.copy().run(conv_tol=1e-12, conv_tol_grad=1e-7)
    gpu = mf.to_gpu().run(dm0=cp.asarray(cpu.make_rdm1()), conv_tol=1e-12, conv_tol_grad=1e-7)
    ref, got = mag.magnetizability(cpu), mag.magnetizability(gpu)
    assert got['backend'] == 'gpu' and got['magnetic_residual'] < 1e-8
    for key in ('explicit', 'response', 'total'):
        np.testing.assert_allclose(got[key], ref[key], atol=3e-5, rtol=0.)
    nsr = mag.spin_rotation(gpu)
    np.testing.assert_allclose(nsr['shielding'], mag.spin_rotation(cpu)['shielding'], atol=.02)
    np.testing.assert_allclose(mag.rotational_g(gpu)['magnetizability'], got['total'], atol=1e-8)
