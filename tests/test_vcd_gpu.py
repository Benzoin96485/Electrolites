"""Backend and magnetic-integral checks for the public VCD interface."""
import json

import numpy as np
import pytest
from pyscf import dft

import electrolites
from benchmarks.vibrations import VCD_DATA, inputs, scf_driver
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

CASES = json.loads(VCD_DATA.read_text())['cases']


@pytest.mark.parametrize('name', ['per-rhf', 'hydion-uhf', 'per-pbe0', 'rad-pbe'])
def test_vcd_backend(name):
    electrolites.enable('vibrations')
    row = CASES[name]
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol, gpu=True, level=1)
    before = mf.make_rdm1().copy()
    gpu = vib.vcd(mf, cp.asarray(h), mass=mass)
    assert gpu['backend'] == 'gpu'
    assert max(gpu['magnetic_residual'], gpu['response_residual']) < 1e-8
    cp.testing.assert_array_equal(mf.make_rdm1(), before)
    cpu = vib.vcd(scf_driver(row, mol, level=1), h, mass=mass)
    for k in ('apt', 'aat'):
        np.testing.assert_allclose(gpu[k], cpu[k], atol=3e-6, rtol=0)
    np.testing.assert_allclose(gpu['rotatory_strength'], cpu['rotatory_strength'],
                               atol=3e-4, rtol=1e-6)


def test_vcd_native_and_shifted_jk(monkeypatch):
    row = CASES['per-rhf']
    mol, _, mass = inputs(row)
    mf = scf_driver(row, mol, gpu=True)
    monkeypatch.delenv('FASTNMR_HOST2E', raising=False)
    monkeypatch.setenv('FASTNMR_GPU2E', '1')
    direct = vib.vcd(mf, mass=mass)
    monkeypatch.setenv('FASTNMR_HOST2E', '1')
    adjoint = vib.vcd_tensors(mf)
    for k in ('apt', 'aat'):
        np.testing.assert_allclose(direct[k], adjoint[k], atol=5e-7, rtol=0)
    np.testing.assert_allclose(direct['frequency'], row['frequency'][6:], atol=.001, rtol=0)
    np.testing.assert_allclose(direct['rotatory_strength'], row['rotatory_strength'],
                               atol=.0051, rtol=.0064)


@pytest.mark.parametrize('name', ['per-rhf', 'hydion-uhf'])
def test_lda_native(name):
    mol, _, _ = inputs(CASES[name])
    mol.basis = 'sto-3g'
    mol.build()
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='lda,vwn')
    mf.grids.level = 1
    mf.small_rho_cutoff = 0
    gpu = vib.vcd(mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-8))
    cpu = vib.vcd_tensors(mf.run(conv_tol=1e-12, conv_tol_grad=1e-8))
    for k in ('apt', 'aat'):
        np.testing.assert_allclose(gpu[k], cpu[k], atol=3e-6, rtol=0)
