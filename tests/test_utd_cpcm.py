"""Spin-resolved solvated excited states, including first derivatives."""
from functools import partial
import json

import numpy as np
import pytest

from benchmarks import triplet_cpcm, utd_cpcm_orca, utd_population
from benchmarks.utd_cpcm import PARTITIONS, benchmark, differences, molecule, solve
from electrolites import _tda_cpcm, excited_population as ep, td_cpcm, utd_cpcm


@pytest.mark.parametrize('method,tda,eq', [
    ('uhf', False, False), ('pbe', False, True), ('pbe0', True, False),
    ('cam', False, True), ('tpss', True, False),
])
def test_native_solvers(method, tda, eq):
    # Compare the native iterative solver (including UKS Casida) to
    # PySCF's explicit A/B matrices with a separate solvent contraction.
    mol = molecule()
    solver = partial(solve, method=method, tda=tda, equilibrium=eq, optical=2.2, roots=3)
    td, ref = solver(mol, iterative=True), utd_cpcm.analyze(solver(mol))
    result = utd_cpcm.analyze(td, block_size=287)
    for key in ('energy', 'gradient', 'density', 'orbital_response'):
        np.testing.assert_allclose(result[key], ref[key], rtol=0., atol=1.e-7)
    cpcm = result['cpcm']
    assert result['tda'] == tda and cpcm['equilibrium'] == eq
    assert cpcm['transition_eps'] == (80.151 if eq else 2.2)
    assert cpcm['coupling'] < -1.e-5
    np.testing.assert_allclose(cpcm['gradient'], cpcm['ground_gradient']+
                               cpcm['difference_gradient']+cpcm['transition_gradient'], atol=1.e-13)
    assert abs(result['gradient'].sum(axis=0)).max() < 1.e-9
    d = ep.densities(td, relaxed=True)
    np.testing.assert_allclose(d['relaxed'], result['density'], rtol=0., atol=1.e-9)
    assert d['cpcm']['coupling'] == pytest.approx(cpcm['coupling'], abs=1.e-13)


@pytest.mark.parametrize('case,fields,surface', [
    ('nh2-uhf-rpa-opt-1', 'all', 'ISWIG'),
    ('ch2-pbe0-tda-eq-2', 'basic', 'SWIG'),
    ('nh2-cam-rpa-opt-1', 'optical', 'ISWIG'),
])
def test_energy_derivatives(case, fields, surface):
    row = benchmark(case, fields=fields, fd='direction', surface=surface)
    checks = row['checks']
    assert len(checks) == dict(all=10, basic=3, optical=2)[fields]
    for check in checks:
        assert abs(check['error']) < 2.e-8
        assert check['roots'] == [row['state']]*4 and check['min_overlap'] > .999
    np.testing.assert_allclose(row['traces'], molecule(case.split('-')[0]).nelec, atol=1.e-10)


def test_frozen_asymmetric_spin_masks():
    solver = partial(solve, method='uhf', frozen=([0, 6], [0]), tda=True)
    td = solver(molecule())
    r = utd_cpcm.analyze(td)
    p = ep.analyze(td, methods=PARTITIONS, level=2, relaxed=True)
    checks = differences(td, 1, solver, p, r['density'], gradient=r['gradient'], fd='axis')
    assert max(abs(row['error']) for row in checks) < 2.e-8


def test_no_nuclear_integrals_for_populations(monkeypatch):
    td = solve(molecule('ch2'), 'pbe0', tda=True)
    q = td._scf.with_solvent._intermediates['q'].copy()
    d = ep.densities(td, state=2)

    def forbidden(*args, **kwargs):
        pytest.fail('nuclear derivative called by population analysis')

    monkeypatch.setattr(_tda_cpcm.Field, 'first', forbidden)
    monkeypatch.setattr(utd_cpcm, '_cpu_integrals', forbidden)
    rr = ep.densities(td, state=2, relaxed=True)
    for key in ('unrelaxed', 'attachment', 'detachment', 'transition', 'difference'):
        np.testing.assert_array_equal(rr[key], d[key])
    p = ep.analyze(td, state=2, methods=PARTITIONS, level=2, relaxed=True)
    for method in PARTITIONS:
        # Hirshfeld integrates the density on a finite real-space grid.
        tol = 2.e-6 if method == 'hirshfeld' else 1.e-10
        assert abs(p[method]['charges'].sum()) < tol
        assert abs(p[method]['spin'].sum()-2) < tol
        assert abs(p[method]['orbital_response_spin'].sum()) < tol
    np.testing.assert_array_equal(td._scf.with_solvent._intermediates['q'], q)


def test_closed_shell_charge_cancellation():
    mol = molecule('water')
    td = solve(mol)
    r = utd_cpcm.analyze(td)
    triplet = triplet_cpcm.solve(mol)
    ref = td_cpcm.analyze(triplet)
    assert r['cpcm']['coupling'] == pytest.approx(0., abs=1.e-16)
    assert abs(r['cpcm']['transition_gradient']).max() < 1.e-14
    np.testing.assert_allclose(r['gradient'], ref['gradient'], rtol=0., atol=1.e-8)
    np.testing.assert_allclose(r['density'].sum(axis=0), ref['density'], rtol=0., atol=1.e-8)
    # Changing the TD dielectric is legitimate for a zero transition charge.
    td.with_solvent.eps = 3.1
    td.with_solvent.build()
    np.testing.assert_allclose(utd_cpcm.kernel(td), r['gradient'], rtol=0., atol=1.e-9)
    with pytest.raises(NotImplementedError, match='unrestricted'):
        utd_cpcm.kernel(triplet)


def test_vacuum_limit():
    td = solve(molecule(), eps=1., optical=1.)
    vac = utd_population.dense(td._scf.undo_solvent(), tda=False)
    r = utd_cpcm.analyze(td)
    d = ep.densities(vac, relaxed=True)
    np.testing.assert_allclose(r['density'], d['relaxed'], rtol=0., atol=2.e-10)
    np.testing.assert_allclose(r['cpcm']['gradient'], 0., rtol=0., atol=1.e-14)
    assert 'cpcm' not in d
    with pytest.raises(NotImplementedError, match='LR-C-PCM'):
        utd_cpcm.kernel(vac)


def test_grid_and_phase():
    td = solve(molecule(), method='tpss')
    r = utd_cpcm.analyze(td)
    assert abs(r['grid_gradient']).max() > 1.e-6
    xy = td.xy[0]
    td.xy[0] = tuple(tuple(-a for a in part) for part in xy)
    fixed = utd_cpcm.kernel(td, grid_response=False, block_size=288)
    np.testing.assert_allclose(r['gradient']-r['grid_gradient'], fixed, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(ep.densities(td, relaxed=True)['relaxed'], r['density'], atol=1.e-10)


def test_state_guards(monkeypatch):
    td = solve(molecule())
    for invalid in (False, 0, -1, 1.5, 5):
        with pytest.raises(ValueError):
            utd_cpcm.kernel(td, invalid)
    for options in (dict(tol=np.nan), dict(max_cycle=False), dict(block_size=-1),
                    dict(grid_response=0), dict(root_tol=0.)):
        with pytest.raises(ValueError):
            utd_cpcm.kernel(td, **options)
    td.converged[0] = False
    with pytest.raises(ValueError, match='did not converge'):
        utd_cpcm.kernel(td)
    td.converged[0] = True
    pair = td.xy[0]
    x = tuple(a/np.sqrt(sum((b*b).sum() for b in pair[0])) for a in pair[0])
    td.xy[0] = (x, (0, 0))
    with pytest.raises(ValueError, match='solver'):
        utd_cpcm.kernel(td)
    td.xy[0] = pair
    with monkeypatch.context() as m:
        m.setattr(td._scf, 'e_tot', np.nan)
        with pytest.raises(ValueError, match='SCF energy'):
            utd_cpcm.kernel(td)
    with monkeypatch.context() as m:
        m.setattr(td._scf, 'max_memory', np.nan)
        with pytest.raises(ValueError, match='finite'):
            utd_cpcm.kernel(td)
    td.e[0] += .02
    with pytest.raises(RuntimeError, match='eigenvector residual'):
        ep.densities(td, relaxed=True)
    td.e[0] = td.e[1]
    with pytest.raises(NotImplementedError, match='degenerate'):
        utd_cpcm.kernel(td)
    monkeypatch.setattr(td._scf, 'max_memory', .001)
    with pytest.raises(MemoryError, match='workspace'):
        ep.densities(td, relaxed=True)


def test_stale_fields():
    td = solve(molecule())
    ground, target = td._scf.with_solvent, td.with_solvent
    target.eps = 2.8
    with pytest.raises(ValueError, match='stale'):
        utd_cpcm.kernel(td)
    target.build()
    with pytest.raises(RuntimeError, match='eigenvector residual'):
        ep.densities(td, relaxed=True)
    target.lebedev_order = 17
    target.build()
    with pytest.raises(NotImplementedError, match='same C-PCM cavity'):
        utd_cpcm.kernel(td)
    target.lebedev_order = 11
    target.build()
    ground.eps = 3.
    ground.build()
    with pytest.raises(ValueError, match='stale static'):
        ep.densities(td, relaxed=True)
    ground.frozen = True
    with pytest.raises(NotImplementedError, match='unfrozen'):
        utd_cpcm.kernel(td)


def test_archive_selects_same_spin_and_state():
    archive = utd_cpcm_orca
    with np.load(archive.ARCHIVE) as data:
        cases = json.loads(str(data['cases']))
        assert len(cases) == 20
        for name, deck in archive.inputs():
            row = cases[name]
            assert row['input'] == deck and row['gap'] > 1.e-4
            system = name.split('-')[0]
            s = data[system+'_overlap']
            for suffix in ('', '_ur'):
                blocks = data[name+suffix]
                assert blocks.shape == (2, *s.shape)
                tr = np.einsum('ij,sij->s', s, blocks)
                np.testing.assert_allclose(tr, molecule(system).nelec, rtol=0., atol=1.e-7)
    with np.load(archive.PROBE_ARCHIVE) as data:
        larger = json.loads(str(data['cases']))
        checks = json.loads(str(data['checks']))
        assert len(larger) == len(checks) == 2*len(archive.PROBES)
        for key, check in checks.items():
            name, field = key.rsplit('-', 1)
            target = -cases[name]['dipole'][2] if field == 'field' else cases[name]['gradient'][2]
            assert check['target'] == target
            a, b, c, d = (row['energy'] for row in check['probes'])
            estimate = (8*(c-d)-(a-b))/(6*check['step'])
            assert abs(estimate-target) < 4.e-6


def test_point_potential_isolated_from_native_solver():
    with np.load(utd_cpcm_orca.ARCHIVE) as data:
        name = 'ch2-uhf-rpa-opt'
        with utd_cpcm_orca.point_potential():
            match = utd_cpcm_orca.compare(data, name)
        native = utd_cpcm_orca.compare(data, name)
    assert match['points'] == native['points'] == 220
    assert match['pair'] == native['pair'] == ['2b', '4b']
    assert native['surface_errors']['potential'] > 1.e-4
    assert match['surface_errors']['potential'] < 1.e-7
    for key in ('energy', 'excitation', 'gradient', 'relaxed_mulliken_charges', 'relaxed_lowdin_spin'):
        assert match['errors'][key] < 1.e-6
        assert native['errors'][key] > 1.e-6
