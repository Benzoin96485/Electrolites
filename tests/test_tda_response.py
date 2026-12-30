"""Dipole and quadrupole response of isolated restricted TDA states."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.dft import libxc

from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_response import ORIGIN, benchmark, differences, orca, reference
from benchmarks.tda_response_orca import CASES, archive, inputs, report
from benchmarks.triplet_cpcm import solve
from electrolites import _tda_cpcm, _tda_grid, _tda_integrals, tda_response as response


def test_finite_field_archive():
    rows = archive()
    decks = dict(inputs())
    assert len(decks) == 75 and decks.keys() == rows.keys()
    assert all(deck.endswith('*\n') and ' EnGrad ' in deck for deck in decks.values())
    for r in report(rows):
        assert r['gap'] > .018 and r['overlap'] > .9996 and r['other'] < .027
        assert r['dipole'] < 4.e-7
        assert r['reciprocity'] < 2.5e-5 and r['second'] < 4.5e-5


def test_orca_energies_and_relaxed_dipoles():
    rows = list(orca())
    assert tuple(r['case'] for r in rows) == CASES
    for r in rows:
        assert r['energy'] < 3.e-9 and r['dipole'] < 4.e-7
        a, b, c = r['errors']
        assert max(b[k]/a[k] for k in b) < .27
        assert c['response'] < 2.6e-5 and c['energy_response'] < 4.5e-5
        assert c['dipole'] < 4.e-7


@pytest.mark.parametrize('case,point', [
    ('hf-s1-vac', False), ('hf-s2-vac', False), ('hf-t1-eq', False), ('hf-s1-opt', True),
    ('lda-s1-vac', False), ('pbe-t1-opt', False), ('pbe0-s1-eq', True),
    ('cam-t1-vac', False), ('tpss-s1-opt', False), ('tpssh-t1-eq', True)])
def test_reoptimized_mixed_field(case, point):
    method = case.split('-')[0]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    row = benchmark(case, point=point)
    assert row['density'] < 2.e-9 and row['minimum_overlap'] > .999
    err = row['errors'][-1]
    assert err['energy_slope'] < 2.e-9
    assert err['energy_curvature'] < 3.e-6
    assert err['moment_derivative'] < row['errors'][1]['moment_derivative']
    assert row['refined_moment_derivative'] < 5.e-8
    if case.endswith('vac'):
        assert row['ground'] < 1.e-8
    else:
        assert row['cpcm']['equilibrium'] is case.endswith('eq')
        assert (row['cpcm']['solute_potential'] == 'point') is point


def test_general_operators_and_covariance():
    build, state = reference('hf-s2-vac')
    td = build()
    mol = td.mol
    rng = np.random.default_rng(50)
    u = rng.standard_normal((3, mol.nao, mol.nao))
    fields = .07*(u+u.swapaxes(1, 2))
    fields[0] = mol.intor_symmetric('int1e_ovlp')
    before = fields.copy()
    r = response.operators(td, fields, state)
    np.testing.assert_array_equal(before, fields)
    assert abs(r['gradient'][0]-mol.nelectron) < 1.e-10
    assert abs(r['excitation_gradient'][0]) < 1.e-10
    assert max(abs(r['hessian'][0])) < 1.e-10
    assert r['spin'] == 'singlet' and r['state'] == 2
    assert r['excitation'] == td.e[1]
    for key in ('gradient', 'hessian'):
        np.testing.assert_allclose(r[key], r['excitation_'+key]+r['ground_'+key], atol=1.e-12)
    for key in ('asymmetry', 'root_residual', 'orbital_residual', 'cpscf_residual', 'cptda_residual'):
        assert r[key] < 1.e-9
    m = rng.standard_normal((4, len(u)))
    a = response.operators(td, np.einsum('ki,imn->kmn', m, fields), state)
    np.testing.assert_allclose(a['gradient'], m @ r['gradient'], rtol=0., atol=1.e-10)
    np.testing.assert_allclose(a['hessian'], m @ r['hessian'] @ m.T, rtol=0., atol=1.e-9)
    err = differences(td, state, r, build, fields, np.zeros(3), np.eye(3), .001)['errors'][-1]
    assert err['energy_slope'] < 1.e-9 and err['energy_curvature'] < 4.e-6
    assert err['moment_derivative'] < 1.e-7


def test_charged_origin_shift_and_one_configuration():
    mol = gto.M(atom='He 0 0 0; H .2 -.3 1.', basis='sto-3g', charge=1, verbose=0)
    td = solve(mol, singlet=False, tda=True, eps=None)
    a = response.analyze(td)
    b = response.analyze(td, origin=ORIGIN)
    assert np.isinf(a['separation']) and a['spin'] == 'triplet'
    np.testing.assert_allclose(b['dipole'], a['dipole']-ORIGIN, atol=1.e-10)
    np.testing.assert_allclose(b['dipole_dipole'], a['dipole_dipole'], atol=1.e-10)
    # One triplet electron in each of the two orbitals, a fixed density.
    np.testing.assert_allclose(b['hessian'], 0., atol=2.e-10)
    assert abs(a['ground_hessian']).max() > 1.
    assert abs(b['traceless_quadrupole'][:3].sum()) < 1.e-12


def test_multipole_translation_and_traces():
    td = reference('hf-t1-vac')[0]()
    a = response.analyze(td)
    b = response.analyze(td, origin=ORIGIN)
    assert np.linalg.eigvalsh(a['ground_hessian']).max() < 1.e-10
    change = np.eye(9)
    for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)], 3):
        change[k, i] -= ORIGIN[j]
        change[k, j] -= ORIGIN[i]
    np.testing.assert_allclose(b['gradient'], change @ a['gradient'], atol=1.e-10)
    np.testing.assert_allclose(b['hessian'], change @ a['hessian'] @ change.T, atol=1.e-10)
    np.testing.assert_allclose(b['traceless_dipole_quadrupole'][:, :3].sum(1), 0., atol=1.e-10)
    np.testing.assert_allclose(b['traceless_quadrupole_quadrupole'][:3].sum(0), 0., atol=1.e-10)
    np.testing.assert_allclose(response.polarizability(td), b['dipole_dipole'], atol=1.e-10)
    np.testing.assert_allclose(b['quadrupole_dipole'], b['dipole_quadrupole'].T, atol=1.e-10)


def test_static_field_avoids_moving_grid_and_cavity(monkeypatch):
    td = reference('lda-s1-opt', point=True)[0]()
    mf = td._scf
    c, energy, amps = mf.mo_coeff.copy(), td.e.copy(), td.xy[0][0].copy()

    def forbidden(*args, **kwargs):
        pytest.fail('found a nuclear derivative in the static field response')

    for module, names in ((_tda_grid, ('first', '_fields', '_blocks')),
                          (_tda_integrals, ('first', 'second')),
                          (_tda_cpcm.Field, ('first', '_second_integrals', '_second_surface'))):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    r = response.analyze(td)
    np.testing.assert_allclose(response.polarizability(td, block_size=211),
                               r['dipole_dipole'], rtol=0., atol=1.e-8)
    for orig, new in ((c, mf.mo_coeff), (energy, td.e), (amps, td.xy[0][0])):
        np.testing.assert_array_equal(new, orig)


def test_validation_and_isolation():
    td = reference('hf-s1-vac')[0]()
    s = td._scf.get_ovlp()
    for bad in (s, s[None, :-1], s[None][:0], np.triu(s)[None], s[None] > .1,
                (s*np.nan)[None]):
        with pytest.raises(ValueError):
            response.operators(td, bad)
    with pytest.raises(NotImplementedError, match='real'):
        response.operators(td, 1j*s[None])
    for args in (dict(state=True), dict(state=0), dict(min_gap=-.2),
                 dict(root_tol=np.inf), dict(block_size=.2), dict(origin=[1., 2.])):
        with pytest.raises(ValueError):
            response.analyze(td, **args)
    with pytest.raises(MemoryError, match='max_memory'):
        response.operators(td, np.repeat(s[None], 100, axis=0), max_memory=.01)
    a = response.analyze(td)
    # Truncate the reported spectrum. The omitted state must still enter
    # both the response and the isolation guard.
    td.nstates = 1
    td.e, td.xy, td.converged = td.e[:1], td.xy[:1], td.converged[:1]
    b = response.analyze(td)
    np.testing.assert_allclose(a['hessian'], b['hessian'], atol=1.e-11)
    with pytest.raises(ValueError, match='isolated'):
        response.polarizability(td, min_gap=a['separation']+.01)
    td.e[0] += .001
    with pytest.raises(RuntimeError, match='eigenvector residual'):
        response.polarizability(td)
    full = solve(td.mol, tda=False, singlet=True, eps=None)
    with pytest.raises(NotImplementedError, match='Tamm'):
        response.polarizability(full)
