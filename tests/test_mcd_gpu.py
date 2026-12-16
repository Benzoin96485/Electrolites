"""Molecular magnetic spectra on the GPU response and CAS paths."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks.mcd import CASES, build_reference, calculate
from electrolites import mcd

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def check_models(cpu, gpu, temperature):
    assert gpu.metadata['backend'] == gpu.metadata['somf_device'] == 'gpu'
    np.testing.assert_allclose(cpu.energies, gpu.energies, rtol=0, atol=1e-8)
    grid = np.linspace(.25, 25., 800)

    def spectra(model):
        r = mcd.analyze(model, 5., temperature=temperature, semiclassical=True)
        for gauge in ('length', 'velocity', 'semiclassical'):
            yield mcd.spectrum(r, grid, gauge=gauge)

    for a, b in zip(spectra(cpu), spectra(gpu)):
        for key in ('absorption', 'cd', 'natural_cd', 'mcd'):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-5, atol=1e-8, err_msg=key)
    a, b = [x.magnetic_response(temperature, [2., -3., 4.]) for x in (cpu, gpu)]
    np.testing.assert_allclose(a.moment_mu_b, b.moment_mu_b, rtol=0, atol=1e-8)


@pytest.mark.parametrize('xc,tda,convention', [
    (None, True, 'singles'), (None, False, 'singles'), ('pbe0', True, 'singles'),
    ('pbe', False, 'singles'), (None, False, 'orca7'), ('pbe0', True, 'orca7'),
])
def test_response(xc, tda, convention):
    mol = gto.M(atom='O .02 0 0; H 0 .73 .6; H .02 -.8 .58', basis='sto-3g', verbose=0)
    mf = dft.RKS(mol, xc=xc) if xc else scf.RHF(mol)
    if xc:
        mf.grids.level = 2
        mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    cpu = mcd.run(mf, 3, tda=tda, somf_device='cpu', convention=convention)
    device = mf.to_gpu()
    gpu = mcd.run(device, 3, tda=tda, somf_device='gpu', convention=convention)
    assert gpu.metadata['response_backend'] == 'gpu'
    check_models(cpu, gpu, 300.)
    if not tda:
        # Explicit host postprocessing also accepts device amplitudes.
        host = mcd.run(device, 3, tda=False, backend='cpu', convention=convention)
        check_models(host, gpu, 300.)


def test_kramers():
    case = CASES['h2cn-low']
    cpu = calculate(build_reference(case), case)
    gpu = calculate(build_reference(case, True), case, True)
    check_models(cpu, gpu, 4.)
