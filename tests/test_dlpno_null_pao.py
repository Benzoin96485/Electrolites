"""An AO in the occupied span has no PAO, including in orbital response."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.cc import dfuccsd

from electrolites.dlpno import setup
from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO


AUX = 'cc-pvdz-ri'
FULL = dict(triples=None, auxbasis=AUX, T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0.,
            T_CUT_MKN=0., T_CUT_DO_IJ=-1., T_CUT_PRE=0., T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0.,
            T_CUT_DO_UV=-1., S_CUT=1e-10, E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10,
            T_CUT_ITER=0., MAXITER=150)


def test_projected_column_support():
    # Keep an ordinary small projection. Remove only numerical zero columns.
    p = np.diag([0., 2e-16, 1e-8, .8])
    with np.errstate(divide='raise', invalid='raise'):
        v = setup.normalize_paos(p, np.eye(4))
        np.testing.assert_array_equal(v, np.diag([0., 0., 1., 1.]))
        x, e = setup.orthocanonicalize(v.T @ v, np.diag([1., 1., 2., 3.]), 1e-9)
        np.testing.assert_array_equal(x[:2], 0.)
        np.testing.assert_allclose(e, [2., 3.])


@pytest.fixture(scope='module')
def nitrogen():
    basis = {'N': gto.basis.load('sto-3g', 'N') + [[2, [.8, 1.]]]}
    mol = gto.M(atom='N 0 0 0', spin=3, basis=basis, verbose=0)
    rh = scf.ROHF(mol).run(conv_tol=1e-13)
    uh = scf.UHF(mol).run(conv_tol=1e-13)
    assert rh.converged and uh.converged and abs(rh.e_tot - uh.e_tot) < 1e-11
    cc = dfuccsd.UCCSD(uh)
    cc.with_df.auxbasis = AUX
    cc.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    assert cc.converged
    return rh, cc.e_corr


def _device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('no GPU')
    return cp


@pytest.mark.parametrize('device', [False, True])
def test_atomic_zero_paos(nitrogen, device):
    mf, canonical = nitrogen
    cls = CPUUDLPNO
    if device:
        _device()
        from electrolites.dlpno.uhf import UDLPNO as cls
    s = cls(mf, reference='rohf', frozen_core=False, c_lmo=mf.mo_coeff[:, :5], **FULL)
    s.kernel()
    assert s.e['ccsd'] == pytest.approx(canonical, abs=2e-9, rel=0.)
    # All s and p columns vanish. Only the d shell is virtual.
    np.testing.assert_array_equal(s.orb.C_pao[:, :5], 0.)
    np.testing.assert_allclose(s.orb.S_pao[5:, 5:], np.eye(5), atol=1e-13)
    assert all(x.shape[1] == 5 for x in s.Xpno)


def _solve(open_shell, dz):
    # The out-of-plane p orbital has exactly zero projection in a planar
    # minimal basis, even at the independently displaced geometries.
    mol = gto.M(atom=[('N' if open_shell else 'O', (0., 0., 0.)),
                      ('H', (0., 1.46, 1.11+dz)), ('H', (0., -1.52, 1.06))],
                spin=int(open_shell), basis='sto-3g', unit='Bohr', verbose=0)
    mf = (scf.ROHF if open_shell else scf.RHF)(mol)
    mf.run(conv_tol=1e-14, conv_tol_grad=1e-10)
    assert mf.converged
    s = (CPUUDLPNO if open_shell else CPUDLPNO)(mf, **FULL)
    s.kernel()
    np.testing.assert_array_equal(s.orb.C_pao[:, 2], 0.)
    return s


@pytest.mark.parametrize('open_shell', [False, True])
def test_fixed_support_gradient(open_shell):
    s = _solve(open_shell, 0.)
    grad = s.nuc_grad_method(method='adjoint').kernel()
    assert np.isfinite(grad).all() and np.max(abs(grad.sum(0))) < 1e-8
    for step in (2.e-4, 1.e-4):
        plus, minus = (_solve(open_shell, x*step).e['tot'] for x in (1., -1.))
        np.testing.assert_allclose(grad[1, 2], (plus-minus)/(2*step), atol=2e-7, rtol=0.)
    if not open_shell:
        direct = s.nuc_grad_method(method='direct').kernel(atmlst=[1])
        np.testing.assert_allclose(direct[0], grad[1], atol=1e-8, rtol=0.)


@pytest.mark.parametrize('open_shell', [False, True])
def test_device_gradient(open_shell):
    _device()
    s = _solve(open_shell, 0.)
    host = s.nuc_grad_method(method='adjoint').kernel()
    device = s.nuc_grad_method(method='adjoint', backend='cupy').kernel()
    np.testing.assert_allclose(device, host, atol=1e-8, rtol=0.)
