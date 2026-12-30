"""Stationary properties of fixed-orbital regularized and spin-scaled DF-MP2."""
import numpy as np
from pyscf import gto, scf
import pytest

from electrolites.oomp2 import MP2, _gaussian_body


AUX = 'def2-svp-ri'
R = dict(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='6-31g')
# A bent doublet. A generic AO field splits the open pi shell of linear OH.
U = dict(atom='N 0 0 0; H 0 .802 .614; H .1 -.803 .617', spin=1, basis='6-31g')
TRIPLET = dict(atom='H 0 0 0; H 0 0 1.5', spin=2, basis='def2-svp')
FIT = 'def2-universal-jkfit'


def solve(mol, *, fit=False, field=None, uhf=False):
    mf = (scf.UHF if uhf or mol.spin else scf.RHF)(mol)
    if fit:
        mf = mf.density_fit(auxbasis=FIT)
    if field is not None:
        h = mf.get_hcore() + field
        mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=180)
    assert mf.converged
    return mf


def test_gaussian_ties_and_small_gaps():
    rng = np.random.default_rng(36)
    k = rng.normal(size=(5, 9))
    # Repeated and nearly repeated eigenvalues, strong and weak damping.
    d = np.array([0., 0., 1.e-14, .5, 20.])[:, None]+np.geomspace(1.e-7, 4., 9)
    for s in (.01, .9, 33.):
        vals, vecs = np.polynomial.legendre.leggauss(350)
        expected = np.zeros((5, 5))
        for z, w in zip((vals+1)*.5, vecs*.5):
            # An integral of f' along the line segment, independent of f[x,y].
            x = z*d[:, None] + (1.-z)*d[None, :]
            df = -np.expm1(-s*x*x)/x**2 - 2*s*np.exp(-s*x*x)
            expected += w*np.einsum('ik,jk,ijk->ij', k, k, df)
        for budget in (10, 1 << 20):
            np.testing.assert_allclose(_gaussian_body(np, s, k, d, budget=budget), expected,
                                       rtol=1.e-10, atol=2.e-10)


@pytest.mark.parametrize('case,fit,options', [
    (R, False, dict(kappa=1.2, frozen=1)), (R, True, dict(sigma=.8)),
    (R, True, dict(sigma2=.65, frozen=1, c_os=1.2, c_ss=1/3)),
    (U, False, dict(kappa=.75, c_os=1.3, c_ss=0.)), (U, True, dict(sigma=.9, frozen=1)),
    (U, False, dict(sigma2=.45, frozen=1)), (U, True, dict(frozen=1)),
    (TRIPLET, False, dict(kappa=1.1))])
def test_density_and_nuclei(case, fit, options):
    mol = gto.M(**case, verbose=0)
    rng = np.random.default_rng(11)
    move = rng.normal(size=(mol.natm, 3))
    field = rng.normal(size=(mol.nao, mol.nao))
    field = (field+field.T)/4.
    # Detached energy-only runs must reoptimize the SCF at every point.
    def run(m=mol, matrix=None):
        return MP2(solve(m, fit=fit, field=matrix), AUX, **options).run()

    def derivatives(s):
        m = mol.set_geom_(mol.atom_coords()+s*move, unit='Bohr', inplace=False)
        return np.array([run(m).e_tot, run(matrix=s*field).e_tot])

    mp = run()
    assert mp.response_diagnostics is None
    g, dm = mp.gradient(), mp.make_rdm1()
    assert mp.response_diagnostics['residual'] < 1.e-9
    assert mp.response_diagnostics['stationarity'] < 1.e-7
    if mp.uhf:
        assert np.allclose(np.einsum('sij,ij->s', dm, mp.s1), mp.nocc, atol=1.e-10, rtol=0)
        dm = dm.sum(axis=0)
    assert abs(np.sum(dm*mp.s1)-mol.nelectron) < 1.e-10
    assert abs(g.sum(axis=0)).max() < 2.e-8
    dipole = mol.atom_charges() @ mol.atom_coords()-np.einsum('ij,kij->k', dm, mol.intor('int1e_r'))
    assert abs(mp.dipole(unit='AU')-dipole).max() < 1.e-10
    f1, f2 = [(derivatives(h)-derivatives(-h))/(2*h) for h in (1.e-3, 5.e-4)]
    np.testing.assert_allclose([np.sum(move*g), np.sum(dm*field)], (4*f2-f1)/3,
                               atol=1.e-7, rtol=0)


def test_hf_limit_and_reuse():
    mf = solve(gto.M(**R, verbose=0))
    mp = MP2(mf, AUX, sigma2=.7, c_os=0., c_ss=0.)
    with pytest.raises(ValueError, match='run MP2'):
        mp.make_rdm1()
    mp.run()
    np.testing.assert_allclose(mp.make_rdm1(), mf.make_rdm1(), rtol=0, atol=1.e-12)
    np.testing.assert_allclose(mp.gradient(), mf.nuc_grad_method().kernel(), rtol=0, atol=1.e-9)
    assert mp.response_diagnostics['max_vo'] == 0.
    mp.c_ss = 1.
    with pytest.raises(ValueError, match='rerun'):
        mp.gradient()
    mp.run()
    assert mp.response_diagnostics is None
    mp.dipole()
    assert mp.response_diagnostics['max_vo'] > 1.e-6
    mf.mo_coeff[:, 0] *= -1
    with pytest.raises(ValueError, match='orbitals changed'):
        mp.make_rdm1()
    mp.run()
    mf.converged = False
    with pytest.raises(ValueError, match='rerun'):
        mp.dipole()
    with pytest.raises(ValueError, match='converge'):
        mp.kernel()
    assert not mp.converged


@pytest.mark.parametrize('kind', ['kappa', 'sigma', 'sigma2', None])
def test_uhf_closed_shell_limit(kind):
    mol = gto.M(**R, verbose=0)
    opt = {} if kind is None else {kind: .7}
    mfs = [solve(mol, uhf=x) for x in (False, True)]
    a, b = [MP2(m, AUX, frozen=1, c_os=1.2, c_ss=1/3, **opt).run() for m in mfs]
    assert abs(a.e_tot-b.e_tot) < 1.e-9
    assert abs(a.gradient()-b.gradient()).max() < 2.e-8
    assert abs(a.make_rdm1()-b.make_rdm1().sum(axis=0)).max() < 2.e-8


def test_guard_noncanonical_core_and_solver(monkeypatch):
    from electrolites import _nuclear_response

    mf = solve(gto.M(**R, verbose=0))
    mp = MP2(mf, AUX, frozen=1, kappa=.7).run()
    monkeypatch.setattr(_nuclear_response, '_normalized_solve',
                        lambda action, b, xp, *args: xp.zeros_like(b))
    with pytest.raises(RuntimeError, match='residual'):
        mp.make_rdm1()
    assert mp.response_diagnostics is None
    mf.mo_coeff[:, :2] = mf.mo_coeff[:, :2] @ np.array([[.6, .8], [-.8, .6]])
    mp.run()
    with pytest.raises(ValueError, match='canonical frozen'):
        mp.gradient()


@pytest.mark.parametrize('case,fit,options', [
    (R, False, dict(sigma2=.5, frozen=1)), (R, True, dict(sigma=.5, c_ss=0., c_os=1.3)),
    (U, False, dict(kappa=1.1, frozen=1)), (U, True, dict(sigma2=.7, c_ss=.4)),
    (TRIPLET, False, dict(kappa=1.1))])
def test_gpu(case, fit, options):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    gpu_scf = pytest.importorskip('gpu4pyscf.scf')
    mol = gto.M(**case, verbose=0)
    cpu = solve(mol, fit=fit)
    gpu = (gpu_scf.UHF if mol.spin else gpu_scf.RHF)(mol)
    if fit:
        gpu = gpu.density_fit(auxbasis=FIT)
    gpu.direct_scf_tol = 1.e-14
    gpu.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    assert gpu.converged
    a, b = [MP2(m, AUX, **options).run() for m in (cpu, gpu)]
    assert abs(a.e_tot-b.e_tot) < 5.e-9
    assert abs(a.make_rdm1()-cp.asnumpy(b.make_rdm1())).max() < 1.e-7
    assert b.response_diagnostics['residual'] < 1.e-9
    assert abs(a.gradient()-b.gradient()).max() < 1.e-7
    assert abs(a.dipole()-b.dipole()).max() < 1.e-7
