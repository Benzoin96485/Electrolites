"""Collinear stationarity when there are no equal-spin orbital rotations."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import cc_magnetic, epr_response


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_filled_alpha_empty_beta_cc_state(device):
    if device == 'gpu':
        cp = pytest.importorskip('cupy')
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip('no GPU')
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip('no GPU')
    mol = gto.M(atom='H 0 0 0; H 0 0 1.5', unit='bohr', spin=2, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12)
    assert mf.get_grad(mf.mo_coeff, mf.mo_occ).size == 0
    st = cc_magnetic.solve(mf, device=device)
    assert st.e_corr == 0. and st.residual == 0.
    np.testing.assert_allclose(st.dm, mf.make_rdm1(), atol=1.e-12, rtol=0.)
    cc = cc_magnetic.zfs_spin_spin(st)
    hf = epr_response.zfs(mf, spin_spin='direct', soc=None)
    np.testing.assert_allclose(cc.tensor_cm, hf.tensor_cm, atol=1.e-11, rtol=0.)
