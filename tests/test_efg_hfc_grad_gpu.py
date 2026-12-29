"""Compare GPU and CPU nuclear response and check a native GPU SCF."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

import electrolites
from benchmarks.efg_hfc_grad import COORDS, DIRECTION
from electrolites import efg_hfc as eh

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def _driver(spin, xc, coord=COORDS):
    mol = gto.M(atom=list(zip(('N' if spin else 'O', 'H', 'H'), coord)),
                basis='def2-svp', unit='Bohr', spin=spin, verbose=0)
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
        return mf
    return (scf.UHF if spin else scf.RHF)(mol)


@pytest.mark.parametrize('spin,xc,fitted', [
    (1, None, False), (0, None, False), (1, 'pbe0', False), (0, 'pbe0', False),
    (1, 'pbe0', True), (1, 'tpss', False), (1, 'svwn', False),
])
def test_response(spin, xc, fitted):
    electrolites.enable('efg_hfc')
    mf = _driver(spin, xc)
    if fitted:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    cpu = eh.gradients(mf, tol=1e-11)
    device = mf.to_gpu()
    dm = device.make_rdm1().copy()
    gpu = eh.gradients(device, tol=1e-11)
    cp.testing.assert_array_equal(dm, device.make_rdm1())
    for a, b in zip(cpu, gpu):
        assert b['backend'] == 'gpu' and b['response_residual'] < 1e-8
        for k, val in a.items():
            if isinstance(val, np.ndarray):
                assert isinstance(b[k], np.ndarray)
                np.testing.assert_allclose(val, b[k], atol=4e-6 if k.startswith('dA') else 1e-8,
                                           rtol=0, err_msg=k)


def test_native_gpu_displacements():
    def driver(h):
        mf = _driver(1, 'pbe0', COORDS+h*DIRECTION).to_gpu()
        mf.direct_scf = False
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150)
        assert mf.converged and isinstance(mf.mo_coeff, cp.ndarray)
        return mf

    results = eh.gradients(driver(0), atoms=[0], tol=1e-11)[0]
    h = .003
    moved = [driver(s*h) for s in (-1, 1)]
    minus, plus = [eh.efg(f, atoms=[0])[0] | eh.hfc(f, atoms=[0])[0] for f in moved]
    for k, tol in [('A', .002), ('V', 2e-5), ('rho0', 1e-5)]:
        value = np.einsum('ax...,ax->...', results['d'+k], DIRECTION)
        np.testing.assert_allclose(value, (plus[k]-minus[k])/(2*h), atol=tol, rtol=0)
