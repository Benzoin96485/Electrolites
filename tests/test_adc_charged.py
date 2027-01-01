"""Charged spectra, independent spin counts and degenerate Dyson moments."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_charged as controls, adc_charged_orca as archive, radc_triplet
from electrolites import _adc_symmetric, adc_charged as ions, adc_population, uadc_population


@pytest.mark.parametrize('uhf', [False, True])
@pytest.mark.parametrize('sector', ['ip', 'ea'])
@pytest.mark.parametrize('fit', [False, True])
def test_complete_spectra(uhf, sector, fit):
    controls.tiny(uhf, sector, fit)


@pytest.mark.parametrize('sector,dim', [('ip', 130), ('ea', 93)])
def test_methylene_triplet(sector, dim):
    assert controls.triplet(sector)['roots'] == dim


@pytest.mark.parametrize('uhf', [False, True])
@pytest.mark.parametrize('sector', ['ip', 'ea'])
@pytest.mark.parametrize('solver', ['lanczos', 'rootwise', ions.Rootwise(method='lanczos')])
def test_iterative(uhf, sector, solver):
    controls.tiny(uhf, sector, True, solver=solver, complete=False)


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_closed_shell_and_both_spin_counts(sector):
    mf = radc_triplet.reference('water')
    r = ions.solve(mf, sector, solver='rootwise')
    u = ions.solve(mf.to_uhf(), sector, solver='rootwise')
    assert r.spin_channels == ('both',)
    assert set(u.spin_channels) == {'alpha', 'beta'}
    assert u.window_sizes == (1, 2) and u.requested_nroots == 1
    assert len(u.rootwise_history) == 2
    assert all(set(x) == {'alpha', 'beta'} for x in u.rootwise_history)
    assert set(r.rootwise_history[0]) == {'both'}
    rg, ug = r.pole_groups[0], u.pole_groups[0]
    assert rg.indices == (0,) and ug.indices == (0, 1)
    assert_allclose(u.E, r.E[0], atol=1.e-10)
    assert_allclose(u.P, r.P[0]/2., atol=1.e-9)
    assert_allclose(ug.centroid, r.E[0], atol=1.e-10)
    for order in (0, 1):
        assert_allclose(rg.density(order), ug.density(order), atol=2.e-9)
    for solver, obj, group in ((adc_population, r, rg), (uadc_population, u, ug)):
        state, = solver.solve(obj, group.indices, group_degenerate=True)
        assert_allclose(state.pole_strength, group.pole_strength, atol=1.e-9)
        assert_allclose(state.dyson_density, group.density(), atol=1.e-9)
    with pytest.raises(RuntimeError, match='spectral ranks'):
        ions.solve(mf.to_uhf(), sector, max_roots=1)
    # Falsify the individual ranks without changing the total count.
    u._adc_es.spin_channels = ('alpha', 'alpha')
    report = ions._audit(u, True, 1, 1.e-6, len(u.U))
    assert not report['complete'] and np.array_equal(report['expected'], report['observed'])
    assert not np.array_equal(report['spin_expected']['beta'], report['spin_observed']['beta'])
    u.spin_channels = u.spin_channels[::-1]
    with pytest.raises(RuntimeError, match='spin channel'):
        ions._moments(u, True, report['observed'])


def test_missing_root_retries_and_trims_parent_and_solver(monkeypatch):
    mf = radc_triplet.reference('water')
    baseline = ions.solve(mf, 'ip')
    original = _adc_symmetric.solve_block

    def hide(es, sigma, diag, k, *args, **kwargs):
        if k == 3:  # one requested root plus two guard states
            return tuple(x[1:] for x in original(es, sigma, diag, k+1, *args, **kwargs))
        return original(es, sigma, diag, k, *args, **kwargs)

    monkeypatch.setattr(_adc_symmetric, 'solve_block', hide)
    with pytest.raises(RuntimeError, match='spectral ranks'):
        ions.solve(mf, 'ip', max_roots=1)
    obj = ions.solve(mf, 'ip')
    assert obj.window_sizes == (1, 2)
    for a in (obj, obj._adc_es):
        assert len(a.E) == len(a.P) == len(a.conv) == len(a.residual) == 1
        assert a.X.shape[1] == a.U.shape[1] == 1
        assert_allclose(a.E, baseline.E, atol=1.e-12)
        assert_allclose(a.P, baseline.P, atol=1.e-12)
    assert len(obj._adc_es.guard_energies) == 3


def test_overlapping_margins_beyond_the_observed_interval(monkeypatch):
    mf = radc_triplet.reference('water')
    e = ions.solve(mf, 'ip', 2).E
    margin = (e[1]-e[0])/1.5
    original = ions.radc_count.below
    cuts = []

    def sweep(obj, thresholds, **kw):
        cuts.append(thresholds)
        return original(obj, thresholds, **kw)

    monkeypatch.setattr(ions.radc_count, 'below', sweep)
    with pytest.raises(RuntimeError, match='outer count 2'):
        ions.solve(mf, 'ip', margin=margin, max_roots=1)
    assert len(cuts) == 1
    assert_allclose(cuts[0], [e[0]-margin, e[0]+margin, e[0]+2*margin])
    obj = ions.solve(mf, 'ip', margin=margin)
    assert obj.window_sizes == (1, 2)
    assert obj.rank_check['edge_count'] == 2 and len(obj.pole_groups) == 1
    assert len(cuts) == 3
    assert_allclose(obj.rank_check['counts']['threshold'], cuts[-1][:-1])
    assert_allclose(obj.E, e, atol=1.e-12)


def test_pi_projector_under_rotation():
    mf = radc_triplet.reference('lih')
    obj = ions.solve(mf, 'ea', 2, solver='lanczos')
    assert obj.window_sizes == (2, 3) and len(obj.lanczos_history) == 2
    g = obj.pole_groups[-1]
    assert g.indices == (1, 2) and np.ptp(g.energies) < 1.e-12
    q = np.linalg.qr(np.random.default_rng(68).normal(size=(2, 2)))[0]
    rotated = replace(g, dyson=g.dyson @ q)
    for order in (0, 1):
        assert_allclose(rotated.density(order), g.density(order), atol=1.e-12)
    dark = replace(g, dyson=np.zeros_like(g.dyson), strengths=np.zeros_like(g.strengths))
    assert dark.centroid is None and dark.first_moment == 0.
    for order in (True, 1.5, 2, -1):
        with pytest.raises(ValueError):
            g.density(order)
    obj.U[:, -1] = obj.U[:, -2]
    with pytest.raises(RuntimeError, match='orthonormal'):
        ions._moments(obj, False, obj.rank_check['observed'])


def test_invalid_requests():
    mf = radc_triplet.reference('hydrogen')
    for kw in (dict(nroots=True), dict(nroots=3), dict(max_roots=0), dict(max_roots=1.5),
               dict(solver='unsupported'), dict(margin=1.e-9), dict(tol_residual=np.inf),
               dict(frozen=[0]), dict(auxbasis='')):
        with pytest.raises(ValueError):
            ions.solve(mf, 'ea', **kw)
    with pytest.raises(TypeError):
        ions.solve(mf, 'ip', gpu='false')
    for sector in ('IP', 'ee', None):
        with pytest.raises(ValueError):
            ions.solve(mf, sector)
    mf.converged = False
    with pytest.raises(RuntimeError):
        ions.solve(mf, 'ip')


def test_native_charge_exits_and_batch_audit():
    rows = archive.archive()
    assert archive.audit(rows) == dict(count=24, guess_abort=5, after_rhs=19, usable=0)
    for key, updates in [('water/ip_dav', dict(exit=0)), ('water/ip_dav', dict(rhs=[])),
                         ('water/ip_dav_n6', dict(nroots=6)),
                         ('lih/ip_each_lan', dict(printed_rhs=[0.])),
                         ('water/ea_each_lan', dict(mode='together'))]:
        with pytest.raises(ValueError):
            archive.audit({**rows, key: {**rows[key], **updates}})
    rows['water/ip_each_dav']['batches'][0]['residual'] = 1.e-5
    with pytest.raises(ValueError):
        archive.audit(rows)
