"""Host and GPU orbital optimizers with the optional SU(2) DMRG solver."""
from importlib.util import find_spec

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, gto, mcscf, scf

from electrolites.dmrg import DMRGCI, MPS

pytestmark = pytest.mark.skipif(find_spec('pyblock2') is None,
                                reason='optional block2 package not installed')


def _orbitals(device, average, density_fit, tmp_path):
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    if device:
        from electrolites import casscf_gpu
        start = casscf_gpu.STATS['eris_s']
        trial = casscf_gpu.CASSCF(mf, 2, 2, density_fit=density_fit)
    else:
        trial = mcscf.CASSCF(mf, 2, 2)
    if density_fit:
        mf = mf.density_fit(auxbasis=trial.with_df.auxbasis)
    ref = mcscf.CASSCF(mf, 2, 2)
    ref.fcisolver = fci.direct_spin0.FCISolver(mol)
    trial.fcisolver = DMRGCI(mol, bond_dim=24, max_cycle=7, one_site=2,
                             scratch=tmp_path, max_memory=384)
    for mc in (ref, trial):
        mc.conv_tol = 1e-9
        mc.conv_tol_grad = 1e-5
        if average:
            mc.state_average_([.6, .4])
            mc.mc2step()
        else:
            mc.kernel()
        assert mc.converged and np.all(mc.fcisolver.converged)
    print('DMRG-SCF', device, density_fit, average, trial.e_tot, ref.e_tot)
    assert isinstance(trial.ci[0] if average else trial.ci, MPS)
    assert_allclose(trial.e_tot, ref.e_tot, rtol=0, atol=1e-9)
    assert_allclose(trial.make_rdm1(), ref.make_rdm1(), rtol=0, atol=2e-5)
    if average:
        assert_allclose(trial.e_states, ref.e_states, rtol=0, atol=1e-8)
    if device:
        print('GPU integrals', casscf_gpu.STATS)
        assert casscf_gpu.STATS['eris_s'] > start


@pytest.mark.parametrize('average', [False, True])
def test_dmrg_scf(average, tmp_path):
    _orbitals(False, average, False, tmp_path)


@pytest.mark.parametrize('density_fit', [False, True])
def test_gpu_orbital_step(density_fit, tmp_path):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no CUDA device')
    pytest.importorskip('gpu4pyscf')
    _orbitals(True, density_fit, density_fit, tmp_path)
