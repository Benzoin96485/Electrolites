"""Contact densities, method transfer safeguards and SI refits for 57Fe."""
from dataclasses import replace

import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import efg_hfc
from electrolites import mossbauer as mb
from electrolites import scalar_rel as sr


MODEL = mb.Protocol('HF', 'Fe basis', 'ligand basis', 'geometry')
LABELS = dict(reference='test scale', source='synthetic')


def test_fit_and_weighted_deletion():
    x = np.array([11814.78, 11815.29, 11814.22, 11816.52, 11819.12, 11817.44])
    y = np.array([.64, .42, .91, .21, -.85, .08])
    w = np.array([4., .8, 1., 3., 11., .5])
    fit = mb.fit(x, y, weights=w, protocol=MODEL, center=11810., **LABELS)
    a = np.column_stack((x-fit.center, np.ones_like(x)))
    aw = a*np.sqrt(w)[:, None]
    yw = y*np.sqrt(w)
    beta = np.linalg.lstsq(aw, yw, rcond=None)[0]
    np.testing.assert_allclose([fit.alpha, fit.beta], beta, atol=2.e-13)
    np.testing.assert_allclose(fit.predict(x), a @ beta)
    reg = fit.regression
    var = np.sum((yw-aw @ beta)**2)/(len(x)-2)
    cov = var*np.linalg.inv(aw.T @ aw)
    np.testing.assert_allclose(reg.covariance, cov)
    np.testing.assert_allclose(fit.mean_se(x), np.sqrt(np.diag(a @ cov @ a.T)))
    assert reg.leverage.sum() == pytest.approx(2.)
    assert reg.rmse == pytest.approx(np.sqrt(np.average(reg.residuals**2, weights=w)))
    for i in range(len(x)):
        mask = np.arange(len(x)) != i
        b = np.linalg.lstsq(aw[mask], yw[mask], rcond=None)[0]
        np.testing.assert_allclose([reg.loo_alpha[i], reg.loo_beta[i]], b, atol=1.e-12)
        assert reg.loo_prediction[i] == pytest.approx(a[i] @ b)
    other = mb.fit(x, y, weights=w*52, protocol=MODEL, **LABELS)
    assert other.center == pytest.approx(np.average(x, weights=w))
    np.testing.assert_allclose(other.predict(x), fit.predict(x))
    np.testing.assert_allclose(other.mean_se(x), fit.mean_se(x))
    assert other.regression.loo_rmse == pytest.approx(reg.loo_rmse)


def test_calibration_scope_and_range():
    fit = mb.Calibration(-.2, .3, 100, MODEL, density_range=(98, 102), **LABELS)
    assert fit.predict(99.) == pytest.approx(.5)
    with pytest.warns(UserWarning, match='outside calibration'):
        assert fit.predict(103.) == pytest.approx(-.3)
    with pytest.raises(ValueError, match='outside calibration'):
        fit.predict([101., 97.], extrapolate='raise')
    assert fit.predict(103., extrapolate='allow') == pytest.approx(-.3)
    with pytest.raises(ValueError, match='covariance'):
        fit.mean_se(101.)
    for x in (np.nan, -4., 3j, np.inf):
        with pytest.raises(ValueError):
            fit.predict(x)
    for kw in (dict(alpha=np.inf), dict(source=''), dict(protocol='B3LYP'),
               dict(density_range=(100., 100.)), dict(reference=None)):
        with pytest.raises(ValueError):
            replace(fit, **kw)


@pytest.mark.parametrize('x, w', [([3., 3., 3.], None), ([1., 2., 2.], None),
                                  ([1., 2., 3.], [1., 2., 0.]), ([1., 2., 3.], [1., 2.]),
                                  ([1., 2.], None), ([1., np.nan, 2.], None)])
def test_bad_calibration_data(x, w):
    with pytest.raises(ValueError):
        mb.fit(x, np.ones(len(x)), weights=w, protocol=MODEL, **LABELS)


def test_romelt_s41_and_s60():
    fit = mb.romelt()
    r = fit.regression
    assert fit.protocol == mb.Protocol('b3lyp5', 'cp(ppp)', 'TZVP', 'TPSS',
                                      environment='pcm/cosmo(eps=80.151)')
    assert fit.alpha == pytest.approx(-.3660698403)
    assert fit.beta == pytest.approx(2.851837136)
    assert r.r2 == pytest.approx(.97518, abs=5.e-6)
    assert r.residual_sd == pytest.approx(.076548898)
    assert r.loo_rmse == pytest.approx(.079679299)
    assert fit.center == 11810.
    assert fit.density_range == (11814.2, 11820.18)
    assert 'fe3cl6' not in r.names
    for name, rho, shift in [('fe2cl4', 11815.25, .90), ('fe6o4', 11820.18, -.87),
                             ('fe3h2o', 11816.40, .51)]:
        i = r.names.index(name)
        assert (r.density[i], r.shift[i]) == (rho, shift)
    for name, slope, intercept in [('fe2cl4', -.36802832, 2.86725275),
                                   ('fe3poro2', -.36690893, 2.85889646),
                                   ('fe4mac', -.36612524, 2.85212565)]:
        i = r.names.index(name)
        np.testing.assert_allclose([r.loo_alpha[i], r.loo_beta[i]], [slope, intercept], atol=1.e-8)


@pytest.mark.parametrize('geometry,basis', [('TPSS', 'TZVP'), ('BP86', 'TZVP'),
                                            ('TPSS', 'def2-TZVPP')])
def test_all_reference_calibrations(geometry, basis):
    for method in ('B3LYP5', 'B2PLYP', 'BP86', 'TPSS', 'TPSSh'):
        if (method, basis) == ('TPSSh', 'def2-TZVPP'):
            with pytest.raises(ValueError):
                mb.romelt(method, ligand_basis=basis)
            continue
        f = mb.romelt(method, ligand_basis=basis, geometry=geometry)
        r = f.regression
        n = 20 if geometry == 'TPSS' else 19
        if method == 'B2PLYP' and (basis != 'TZVP' or geometry != 'TPSS'):
            n = 14
        assert len(r.names) == n
        assert .90 < r.r2 < .99
        assert f.alpha < 0
        a, b = np.polyfit(r.density-11810., r.shift, 1)
        np.testing.assert_allclose([f.alpha, f.beta], [a, b], atol=1.e-11)
    with pytest.raises(ValueError, match='VWN5'):
        mb.romelt('B3LYP')


def _molecule(**kw):
    return gto.M(atom='Fe 0 0 0; H .1 .2 1.8', charge=25, basis='sto-3g', verbose=0, **kw)


def test_point_density_and_calibrated_site():
    mf = scf.RHF(_molecule()).run(conv_tol=1.e-11)
    assert mf.converged
    d = mf.make_rdm1()
    q = mb.analyze(mf)[0]
    ao = mf.mol.eval_gto('GTOval_sph', mf.mol.atom_coords()[:1])
    assert q['rho0'] == pytest.approx((ao @ d @ ao.T).item(), abs=1.e-8)
    assert q['isomer_shift_mm_s'] is None
    assert q['atom'] == 0
    assert q['symbol'] == 'Fe'
    assert q['abs_dEQ_mm_s'] == pytest.approx(efg_hfc.efg(mf)[0]['mossbauer_dEQ_mm_s'])
    np.testing.assert_allclose(q['V'], q['V_el']+q['V_nuc'], atol=1.e-11)
    np.testing.assert_allclose(mb.analyze(mf, dm=(d/2, d/2))[0]['V'], q['V'])
    with pytest.raises(ValueError, match='uncalibrated'):
        mb.lines(q)
    p = mb.protocol(mf, 'synthetic')
    fit = mb.Calibration(-.31, .22, q['rho0'], p, **LABELS)
    site = mb.analyze(mf, calibration=fit, geometry='synthetic')[0]
    assert site['isomer_shift_mm_s'] == pytest.approx(.22)
    peaks = mb.lines(site)
    assert peaks['velocity_mm_s'].mean() == pytest.approx(.22)
    with pytest.raises(ValueError, match='geometry'):
        mb.analyze(mf, calibration=fit)
    with pytest.raises(ValueError, match='geometry'):
        mb.analyze(mf, calibration=fit, geometry='experiment')


@pytest.mark.parametrize('method', ['nr', 'dkh1', 'dkh2', 'x2c'])
def test_finite_nuclear_derivative(method):
    # A deliberately broad Gaussian keeps the fixed-D finite difference
    # above roundoff. d/d<r^2> = d/d(3/(2 zeta)).
    mol = _molecule()
    r2 = 2.e-5
    mol.set_nuc_mod(0, 1.5/r2)
    mf = sr.scalar_relativistic(scf.RHF(mol), method)
    n = mol.nao
    v = np.random.default_rng(49).normal(size=(n, 2))
    d = v @ v.T
    d *= 2/np.trace(d @ mol.intor('int1e_ovlp'))
    q = mb.analyze(mf, dm=d)[0]
    assert q['rho0'] == pytest.approx(sr.contact_density(mf, [0], d)[0], abs=1.e-9)
    assert q['protocol'].nucleus.startswith('GAUSSIAN')

    def h0(x):
        displaced = mol.copy()
        displaced.set_nuc_mod(0, 1.5/x)
        return np.einsum('ij,ji', d, sr.ScalarHelper(displaced, method).get_hcore())

    step = 1.e-7
    fd = (h0(r2+step)-h0(r2-step))/(2*step)
    assert fd == pytest.approx(2*np.pi*26*q['rho0']/3, rel=5.e-6)
    if method == 'nr':
        bare = mb.analyze(scf.RHF(mol), dm=d)[0]
        assert bare['rho0'] == pytest.approx(q['rho0'], abs=1.e-9)
    else:
        assert abs(sr.contact_density(mf, [0], d, False)[0]-q['rho0']) > 1.e-2


def test_open_shell_field():
    # One-electron ion in an s basis has only a Fermi contact term.
    mol = gto.M(atom='Fe 0 0 0', charge=25, spin=1, basis=[[0, [2., 1.]]], verbose=0)
    mf = scf.UHF(mol).run()
    p = mb.analyze(mf, spin=[0, 0, .5])[0]
    assert p['rho0'] == pytest.approx((4/np.pi)**1.5)
    assert p['hfc']['rho_spin'] == pytest.approx(p['rho0'])
    assert p['hfc']['g_N'] == mb.FE57.g_ground
    assert p['field_t'][2] < 0.
    np.testing.assert_allclose(p['hfc']['A_dip'], np.zeros((3, 3)), atol=1.e-10)
    r = mb.lines(p, shift_mm_s=0.)
    assert len(r['strength']) == 6
    np.testing.assert_allclose(r['field_t'], p['field_t'])
    assert len(mb.lines(p, shift_mm_s=0., field_t=np.zeros(3))['strength']) == 1
    with pytest.raises(ValueError, match='exceeds'):
        mb.analyze(mf, spin=[1., 0., 0.])


def test_multiple_iron_sites():
    mol = gto.M(atom='H 0 0 0; Fe 0 0 2; Fe 0 1 -2', basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol)
    dm = np.diag(np.linspace(.5, 1.5, mol.nao))
    sites = mb.analyze(mf, atoms=[2, 1], dm=dm)
    assert [q['atom'] for q in sites] == [2, 1]
    ao = mol.eval_gto('GTOval_sph', mol.atom_coords()[[2, 1]])
    np.testing.assert_allclose([q['rho0'] for q in sites], np.diag(ao @ dm @ ao.T))
    for atoms in ([0], [], [1, 1], [-1], [1.]):
        with pytest.raises(ValueError, match='indices'):
            mb.analyze(mf, atoms=atoms, dm=dm)


def test_transfer_guards():
    def model(basis, xc='b3lyp5'):
        mol = gto.M(atom='Fe 0 0 0; F 0 0 2', spin=1, basis=basis, verbose=0)
        return dft.UKS(mol, xc=xc)
    ref = mb.romelt()
    mf = model(mb.romelt_basis())
    assert mb.protocol(mf, 'TPSS').environment == 'VACUUM'
    with pytest.raises(ValueError, match='environment'):
        mb.analyze(mf, geometry='TPSS', calibration=ref)
    assert mb.protocol(mb.romelt_water(mf), 'TPSS') == ref.protocol
    assert mf.mol.nao == 79
    fit2 = mb.romelt(ligand_basis='def2-tzvpp')
    wet = mb.romelt_water(model(mb.romelt_basis('def2-tzvpp')))
    assert mb.protocol(wet, 'tpss') == fit2.protocol
    edited = mb.romelt_basis()
    edited['Fe'][0][1][0] *= .99
    for changed, label in [(model(edited), 'fe_basis'), (model('def2-svp'), 'ligand_basis'),
                           (model(mb.romelt_basis(), 'b3lyp'), 'method'),
                           (sr.scalar_relativistic(mf, 'x2c'), 'hamiltonian'),
                           (mf.density_fit(), 'density_fitting')]:
        with pytest.raises(ValueError, match=label):
            mb.analyze(changed, geometry='TPSS', calibration=ref)
    mf.mol.set_nuc_mod(0, 2.e8)
    with pytest.raises(ValueError, match='nucleus'):
        mb.analyze(mf, geometry='TPSS', calibration=ref)


def test_bad_density_or_unsupported_method():
    mf = scf.RHF(_molecule())
    n = mf.mol.nao
    with pytest.raises(ValueError, match='converge'):
        mb.analyze(mf)
    for d in (np.eye(n*2), np.tril(np.ones((n, n))), np.ones((3, n, n)), np.full((n, n), np.inf)):
        with pytest.raises(ValueError):
            mb.analyze(mf, dm=d)
    with pytest.raises(NotImplementedError, match='ZORA'):
        mb.analyze(sr.scalar_relativistic(mf, 'zora'), dm=np.eye(n))
    with pytest.raises(NotImplementedError, match='picture change'):
        mb.analyze(mf.x2c(), dm=np.eye(n))
    with pytest.raises(ValueError, match='no iron'):
        mb.analyze(scf.RHF(gto.M(atom='He 0 0 0', verbose=0)))
    ecp = gto.M(atom='Fe 0 0 0', basis='lanl2dz', ecp='lanl2dz', verbose=0)
    with pytest.raises(ValueError, match='all-electron'):
        mb.analyze(scf.RHF(ecp))


def test_grid_setup():
    mf = dft.RKS(_molecule(), xc='b3lyp5')
    mf.grids.atom_grid = {'H': (50, 194)}
    assert mb.configure_grid(mf) is mf
    assert mf.grids.level == 5
    assert mf.grids.atom_grid == {'H': (50, 194), 'Fe': (360, 590)}
    for kw in (dict(angular=79), dict(radial=-1), dict(ligand_level=12)):
        with pytest.raises(ValueError):
            mb.configure_grid(mf, **kw)
    with pytest.raises(ValueError, match='KS'):
        mb.configure_grid(scf.RHF(mf.mol))
    mf.converged = True
    with pytest.raises(ValueError, match='before'):
        mb.configure_grid(mf)
