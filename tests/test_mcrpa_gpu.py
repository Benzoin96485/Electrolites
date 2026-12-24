"""GPU CASSCF references give the CPU linear-response results."""
import numpy as np
import pytest
from pyscf import gto, mcscf, scf

from electrolites import mcrpa
from electrolites.casscf_gpu import CASSCF

WATER = 'O 0 0 0.1; H 0 0.76 -0.48; H 0.1 -0.75 -0.5'


@pytest.mark.parametrize('df', [False, True])
def test_gpu_reference(df):
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    mf = (mf.density_fit() if df else mf).run(conv_tol=1e-12)
    cpu = mcscf.CASSCF(mf, 6, 8)
    cpu.conv_tol, cpu.conv_tol_grad = 1e-9, 1e-5
    cpu = mcrpa.refine(cpu.run())
    gpu = CASSCF(mf, 6, 8)
    # The same stationary point in both programs.
    gpu.mo_coeff, gpu.ci, gpu.converged = cpu.mo_coeff, cpu.ci, True
    y = np.random.default_rng(1).standard_normal((2, mcrpa.Response(cpu).size))
    for triplet in (False, True):
        a, b = (mcrpa.Response(m, triplet=triplet) for m in (cpu, gpu))
        for p, q in zip(a.products(y, y), b.products(y, y)):
            assert abs(p-q).max() < 1e-7
    a, b = mcrpa.run(cpu, 3), mcrpa.run(gpu, 3)
    assert abs(a['energy']-b['energy']).max() < 1e-8
    assert abs(a['f_length']-b['f_length']).max() < 1e-6
    assert abs(mcrpa.polarizability(cpu, .1)-mcrpa.polarizability(gpu, .1)).max() < 1e-5
