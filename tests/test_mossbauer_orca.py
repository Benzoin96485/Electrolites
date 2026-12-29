"""ORCA 7 operator replay and independently converged CP(PPP) checks."""
import json

import numpy as np
import pytest

from benchmarks import mossbauer as ref
from electrolites import mossbauer as mb


@pytest.fixture(scope='module')
def archive():
    return json.loads(ref.DATA.read_text())


def test_orca7_operators(archive):
    assert set(archive) == set(ref.CASES)
    for key, row in archive.items():
        assert row['version'] == '7.0.0'
        shared = row['shared']
        assert abs(shared['rho0']-row['rho0']) < 8.e-8, key
        np.testing.assert_allclose(shared['V'], row['V'], atol=5.1e-8, rtol=0., err_msg=key)
        if 'A_MHz' in row:
            np.testing.assert_allclose(shared['A_MHz'], row['A_MHz'], atol=9.e-5, rtol=0.)
        if 'hcore_error_Eh' in shared:
            assert shared['hcore_error_Eh'] < 4.e-7
        # Explicitly isolate the MHz to velocity conversion.
        assert abs(row['dEQ_mm_s']-row['dEQ_MHz']/11.6) < 5.1e-7, key
        q = mb.quadrupole(row['V'])
        assert abs(q['dEQ_MHz']-row['dEQ_MHz']) < 5.e-5, key
        assert abs(q['dEQ_mm_s']-shared['dEQ_mm_s']) < 2.e-6, key


@pytest.mark.parametrize('key', ['fe3_atom.hf', 'fe3_atom.hf_dkh2_gauss',
                                 'fe3_atom.hf_x2c_gauss', 'fe3_atom.dkh2_i12'])
def test_real_ion_full_scf(archive, key):
    row = archive[key]
    mol = ref.molecule(row['input'], mb.romelt_basis())
    mf = ref._model(mol, row['input'], match_c=True)
    if 'B3LYP' in row['input']:
        mb.configure_grid(mf)
    mf.kernel()
    assert mf.converged
    p = ref._operators(mf, mf.make_rdm1(), 'A_MHz' in row)
    assert abs(mf.e_tot-row['energy_Eh']) < 1.e-7
    assert abs(p['rho0']-row['rho0']) < 2.e-5
    if 'A_MHz' in row:
        np.testing.assert_allclose(p['A_MHz'], row['A_MHz'], rtol=0., atol=3.e-4)
    if 'bare_rho0' in p:
        assert abs(p['bare_rho0']-row['rho0']) > 1000


def test_quadrature_and_density_fitting_controls(archive):
    for mode in ('dkh2', 'x2c'):
        ion = archive['fe3_atom.'+mode]
        reference = archive['fe3_atom.'+mode+'_i12']['rho0']
        assert abs(ion['level3_rho0']-reference) > .4
        assert abs(ion['level5_rho0']-reference) > .01
        assert abs(ion['fresh']['rho0']-reference) < 2.e-5
    target = archive['fe6o4.nr']['rho0']
    fitted = archive['fe6o4.rijcosx']['rho0']
    assert abs(archive['fe6o4.rijdx']['rho0']-fitted) < 2.e-6
    assert abs(archive['fe6o4.cosx_auto']['rho0']-target) < 1.e-4
    assert abs(archive['fe6o4.rijdx_auto']['rho0']-target) < 1.e-4
    assert .175 < mb.romelt().alpha*(fitted-target) < .176


@pytest.mark.parametrize('method', ref.METHODS)
def test_molecular_density_transfer(archive, method):
    cal = ref.validation_fit(archive, method)
    assert cal.alpha < 0
    assert set(cal.regression.names) == set(ref.SITES)
    assert cal.regression.loo_rmse < .2
    for name in ref.SITES:
        row = archive[f'{name}.{method}']
        p = row['fresh']
        assert abs(p['rho0']-row['rho0']) < .003
        assert abs(p['dEQ_mm_s']-row['shared']['dEQ_mm_s']) < .004
        assert abs(p['dEQ_mm_s']-mb.quadrupole(p['V'])['dEQ_mm_s']) < 1.e-9
        if method in ('x2c', 'dkh2'):
            assert abs(p['rho0']-row['rho0']) < abs(p['level5']['rho0']-row['rho0'])
            assert cal.protocol != mb.romelt().protocol


def test_occupied_density_path():
    # A path between two non-collinear occupied spaces must preserve
    # idempotency and particle number, including shared occupied orbitals.
    s = np.diag([4., 1., .25])
    ca = np.array([[.5, 0.], [0., 1.], [0., 0.]])
    cb = np.array([[.5, 0.], [0., .8], [0., 1.2]])
    a, b = ca @ ca.T, cb @ cb.T
    sigma, path = ref._path(s, [a], [b])
    assert sigma == pytest.approx([.8])
    for t in (-.05, 0., .5, 1., 1.05):
        p, = path(t)
        np.testing.assert_allclose(p @ s @ p, p, atol=1.e-13)
        assert np.trace(s @ p) == pytest.approx(2.)
    np.testing.assert_allclose(path(0.)[0], a, atol=1.e-13)
    np.testing.assert_allclose(path(1.)[0], b, atol=1.e-13)


def test_rotation_and_stationary_points(archive):
    p = archive['fe2cl4.rotated']['common_frame']
    assert p['efg_error'] < 8.e-8
    assert p['sigma_min'][0] > .9999
    assert .95 < p['sigma_min'][1] < .97
    a, b = p['optimized']
    assert a['dEQ_mm_s'] < -3.5
    assert b['dEQ_mm_s'] > 3.5
    assert 5.e-5 < a['energy_Eh']-b['energy_Eh'] < 7.e-5
    energies = {t: e for t, e, _ in p['path']}
    assert max(energies[-.05], energies[.05]) < energies[0.] - 1.e-7
    assert min(energies[.95], energies[1.05]) > energies[1.] + 1.e-7
    q = archive['fe2f6.rotated']['common_frame']
    assert q['efg_error'] < 8.e-8
    assert q['sigma_min'][1] < .98
    assert min(q['final_sigma_min']) > .99999


def test_orca_internal_stability(archive):
    a = archive['fe2cl4.stability']
    b = archive['fe2cl4.rotated_stability']
    # Only the unrotated chloride restarts, and restores the sign of
    # the more stable solution without a change of geometry.
    first, last = a['stability_min']
    assert first < -.001
    assert last > .002
    assert a['energy_Eh'] < archive['fe2cl4.nr']['energy_Eh'] - 5.e-5
    assert a['dEQ_mm_s'] > 3.6
    assert abs(a['dEQ_mm_s']-b['dEQ_mm_s']) < .0003
    for site, mode in [('fe2cl4', 'rotated'), ('fe2f6', 'nr'), ('fe2f6', 'rotated')]:
        r = archive[site+('.stability' if mode == 'nr' else '.rotated_stability')]
        result, = r['stability_min']
        assert result > 0.
        assert r['dEQ_mm_s'] == archive[f'{site}.{mode}']['dEQ_mm_s']


@pytest.mark.parametrize('key,spin', [('fe3cl4.nr', 2.5), ('fe6o4.nr', 1.)])
def test_frozen_magnetic_lines(archive, key, spin):
    # Compare both routes to a static powder on the same DFT determinant.
    # Convert the ORCA A tensor at tabulated g, then use physical moments
    # for the nuclear Hamiltonian in both simulations.
    row = archive[key]
    shared = row['shared']
    field = mb.field_from_hfc(row['A_MHz'], [0., 0., spin], isotope=mb.Fe57(mu_ground=.1809/2))
    cal = mb.romelt()
    a = mb.lines(row['V'], field_t=field, shift_mm_s=cal.predict(row['rho0']))
    b = mb.lines(shared['V'], field_t=shared['field_t'], shift_mm_s=cal.predict(shared['rho0']))
    assert len(a['velocity_mm_s']) == 8
    np.testing.assert_allclose(a['velocity_mm_s'], b['velocity_mm_s'], rtol=0., atol=2.3e-5)
    np.testing.assert_allclose(a['strength'], b['strength'], rtol=0., atol=3.e-11)


def test_carbonyl_sign_and_splitting(archive):
    # Pápai and Vankó, JCTC (2013), Table 1, entry 15, sign measured.
    p = archive['feco5.nr']['fresh']
    splitting = mb.quadrupole(p['V'])['dEQ_mm_s']
    assert splitting == pytest.approx(+2.52, abs=.003)
    center = mb.romelt().predict(p['rho0'])
    lines = mb.lines(p['V'], shift_mm_s=center)
    np.testing.assert_allclose(lines['velocity_mm_s'], [-1.38758, 1.13432], atol=1.e-5)


def test_trah_and_mirror_related_minima(archive):
    c = archive['fe2cl4.rotated']['common_frame']
    assert c['internal_stability'] == [False, True]
    first, second = c['optimized']
    stable = c['restarted']
    trah = c['trah']
    assert trah['stable'] and min(trah['eigenvalues']) > .005
    assert trah['gradient_norm'] < 1.e-6
    assert first['energy_Eh']-trah['energy_Eh'] > 6.e-5
    assert abs(stable['energy_Eh']-trah['energy_Eh']) < 1.e-9
    assert abs(stable['dEQ_mm_s']-trah['dEQ_mm_s']) < 1.e-4
    np.testing.assert_allclose(stable['V'], trah['V'], atol=.0006, rtol=0.)
    assert .84 < stable['sigma_min'][1][1] < .85
    assert 1.e-6 < second['energy_Eh']-stable['energy_Eh'] < 2.e-6
    v0 = np.array(second['V'])
    v1 = np.array(stable['V'])
    assert abs(v0-v1).max() > 1.8
    mirror = np.diag([1., 1., -1.])
    np.testing.assert_allclose(mirror @ v0 @ mirror, v1, atol=.002)
    np.testing.assert_allclose(mb.lines(v0)['velocity_mm_s'], mb.lines(v1)['velocity_mm_s'],
                               atol=.00015)
    n = np.array([1., 0., 1.])/np.sqrt(2.)
    assert mb.lines(v0, direction=n)['strength'][0] == pytest.approx(.54856, abs=1.e-5)
    assert mb.lines(v1, direction=n)['strength'][0] == pytest.approx(.34629, abs=1.e-5)


def test_s41_historical_density_transfer(archive):
    cal = mb.romelt()
    original = dict(zip(cal.regression.names, cal.regression.density))
    rho = {n: archive[n+'.nr']['fresh']['rho0'] for n in ref.SITES}
    diff = {n: rho[n]-original[n] for n in rho}
    assert max(diff, key=lambda n: abs(diff[n])) == 'fe2f6'
    assert cal.alpha*diff['fe2f6'] == pytest.approx(.03096, abs=5.e-6)
    with pytest.raises(ValueError, match='outside'):
        cal.predict(rho['fe2f6'], extrapolate='raise')
