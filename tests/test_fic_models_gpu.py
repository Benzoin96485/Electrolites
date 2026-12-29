"""Paired CPU / GPU checks of the projected SD solvers at fixed orbitals."""
import numpy as np
import pytest
from pyscf import gto, mcscf, scf


@pytest.fixture(scope='module')
def reference():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4', basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(conv_tol=1e-12), 2, 2)
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    return mc


def compare(cpu, gpu):
    assert cpu.dimension == gpu.dimension > 0
    energy = abs(cpu.e_corr - gpu.e_corr)
    weight = abs(cpu.c0 - gpu.c0)
    density = abs(cpu.make_rdm1(ao_repr=True) - gpu.make_rdm1(ao_repr=True)).max()
    print(f'CPU vs GPU: dE={energy:.3e}, dc0={weight:.3e}, dD_AO={density:.3e}')
    assert max(energy, weight) < 1e-10
    assert density < 1e-8


@pytest.mark.parametrize('renormalize', [False, True])
def test_paired_series(reference, renormalize):
    from electrolites.fic_nevpt import fic_nevpt

    cpu, gpu = (fic_nevpt(reference, order=7, renormalize=renormalize, backend=backend)
                for backend in ('cpu', 'gpu'))
    compare(cpu, gpu)
    np.testing.assert_allclose(cpu.energies, gpu.energies, atol=1e-11, rtol=0.)


def test_paired_acpf(reference):
    from electrolites.fic_mrci import fic_mrci

    cpu, gpu = (fic_mrci(reference, 'acpf', nfrozen=1, conv_tol=1e-8, backend=backend)
                for backend in ('cpu', 'gpu'))
    assert cpu.converged and gpu.converged
    compare(cpu, gpu)
