"""Coupled and adjoint London tensors of scalar ECPs on a device reference."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, scf

from electrolites import _vcd, vibrations
from test_magnetic_ecp import molecule

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('spin, path, wet', [(0, 'center', False), (1, 'straight', False),
                                             (0, 'straight', True)])
def test_device_ecp(spin, path, wet):
    mol = molecule(small=True, spin=spin)

    def reference(gpu):
        mf = dft.UKS(mol, xc='pbe0') if spin else scf.RHF(mol)
        if spin:
            mf.grids.level = 1
            mf.small_rho_cutoff = 0.
        if gpu:
            mf = mf.to_gpu()
        if wet:
            mf = mf.PCM()
            mf.with_solvent.set(eps=12., lebedev_order=9)
        mf.run(conv_tol=1.e-12, conv_tol_grad=2.e-8, max_cycle=120)
        assert mf.converged
        return mf

    options = dict(ecp_path=path, grid_response=bool(spin))
    host, h = _vcd.response(reference(False), True, 1.e-10, 80, **options)
    mf = reference(True)
    dm = mf.make_rdm1().copy()
    grids = getattr(mf, 'cphf_grids', None)
    dev, k = _vcd.response(mf, True, 1.e-10, 80, **options)
    adj = vibrations.vcd_tensors(mf, **options)
    cp.testing.assert_array_equal(mf.make_rdm1(), dm)
    assert getattr(mf, 'cphf_grids', None) is grids
    assert_allclose(k, h, atol=5.e-6, rtol=0)
    for t in (dev, adj):
        assert t['ecp_path'] == path and t['backend'] == 'gpu'
        assert t['magnetic_residual'] < 1.e-8 and t['response_residual'] < 1.e-8
        for name in ('apt', 'aat'):
            assert isinstance(t[name], np.ndarray)
            assert_allclose(t[name], host[name], atol=3.e-6, rtol=0)
            assert_allclose(t[name], adj[name], atol=1.e-8, rtol=0)
