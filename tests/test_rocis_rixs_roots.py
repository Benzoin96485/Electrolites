"""RIXS maps across spin-free root cutoffs, against separate scattering calculations."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks.rocis import _solve_scf, peak
from benchmarks.rocis_rixs import DATA
from electrolites import rocis, rocis_convergence, rocis_rixs, rocis_soc

CASES = json.loads(DATA.read_text())
NH2 = 'pilot/nh2-18-0-1', (0, 0, 1, 3, 0, 6)
CH2 = 'batch/ch2-001206-011', (0, 0, 1, 2, 0, 5)
POL = np.array([[1., 0., -1j], [0., 1j, 1.]])/np.sqrt(2)
MAPS = ('total', 'direct', 'interference')


@lru_cache(None)
def _mf(name):
    deck = CASES[name]['input']
    return _solve_scf(deck.split('* xyz ')[1], deck.split()[2])


@lru_cache(None)
def _parent(case, soc=1., temperature=10., **kw):
    name, win = case
    return rocis_rixs.analyze(_mf(name), win, soc_scale=soc, temperature=temperature,
                              complete_multiplets=True, **kw)


def _separate(case, retained, soc=1., temperature=10., **kw):
    name, win = case
    n, higher, lower = retained
    if not lower:
        kw.pop('lower_space', None)
    return rocis_rixs.analyze(_mf(name), win, n, higher=higher, lower=lower, soc_scale=soc,
                              temperature=temperature, complete_multiplets=True, **kw)


def _grids(case):
    if case is NH2:
        return np.linspace(402., 421., 41), np.linspace(-1., 35., 37)
    return np.linspace(284., 310., 41), np.linspace(-1., 30., 37)


# Rounding of the independent eigensolutions gives relative differences up to 4e-12.
def _check(point, exact, maps, floor=0., tol=2.e-11):
    np.testing.assert_allclose(point['energies'], exact['energies'], atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(point['populations'], exact['populations'], atol=1.e-12)
    np.testing.assert_allclose(point['core_hole'], exact['core_hole'], atol=1.e-10)
    np.testing.assert_array_equal(point['intermediate'], exact['intermediate'])
    np.testing.assert_array_equal(point['inelastic'], exact['inelastic'])
    np.testing.assert_array_equal(point['final'], maps['final'])
    scale = peak(maps['total'])
    assert scale > 0.
    # A nearly dark map also needs an absolute bound on the parent scale.
    for key in MAPS:
        assert peak(point[key]-maps[key]) < tol*scale+1.e-14*floor
    np.testing.assert_array_equal(point['interference'], point['total']-point['direct'])
    assert min(point['level_shift']) >= -1.e-10


@pytest.mark.parametrize('soc,temperature', [(0., 10.), (1., 0.), (1., 300.)])
def test_nh2_matches_separate_solves(soc, temperature, monkeypatch):
    parent = _parent(NH2, soc, temperature)
    x, y = _grids(NH2)
    opts = dict(gamma_ev=.4, fwhm_ev=.3)
    counts = [(16, 0, 0), (17, 0, 0), (18, 0, 0), (19, 0, 0)]
    separate = [_separate(NH2, c, soc, temperature) for c in counts]
    monkeypatch.setattr(rocis, '_prepare', lambda *a, **kw: pytest.fail('rebuilt CI'))
    monkeypatch.setattr(rocis_soc, '_integrals', lambda *a: pytest.fail('rebuilt SOC'))
    scan = rocis_convergence.rixs(parent, counts + [(None, 0, 0)], x, y, **opts)
    ref = rocis_rixs.spectrum(parent, x, y, **opts)
    for key in MAPS:
        np.testing.assert_array_equal(scan['reference'][key], ref[key])
    for point, exact in zip(scan['points'], separate):
        assert point['retained'] == point['requested']
        maps = rocis_rixs.spectrum(exact, x, y, **opts)
        _check(point, exact, maps)
        w = np.diff(x)
        u = np.diff(y)
        dev = abs(point['total']-ref['total'])
        # Independent two-dimensional trapezoid.
        cell = .25*(dev[1:, 1:]+dev[1:, :-1]+dev[:-1, 1:]+dev[:-1, :-1])
        assert point['l1']['total'] == pytest.approx(w @ cell @ u, rel=1.e-12)
        assert point['relative_l1']['total'] == pytest.approx(
            point['l1']['total']/scan['area'], rel=1.e-14)
    full = scan['points'][-1]
    assert full['retained'] == (20, 0, 0)
    assert max(full['relative_l1'].values()) < 1.e-12
    # A cutoff in the core band changes the map, not just the peak.
    first = scan['points'][0]
    assert first['relative_l1']['total'] > .1
    assert abs(first['peak'][2]/full['peak'][2]-1.) < 1.e-5


@pytest.mark.parametrize('emission,elastic,pol,direct', [
    (True, True, POL, 'level'), (False, True, None, 'level'), (True, False, None, 'state')])
def test_options(emission, elastic, pol, direct):
    parent = _parent(NH2)
    x, y = _grids(NH2)
    axis = dict(emission_ev=np.linspace(370., 405., 43)) if emission else dict(loss_ev=y)
    opts = dict(gamma_ev=.5, fwhm_ev=.35, elastic=elastic, polarization=pol, direct=direct,
                block_size=5, **axis)
    counts = [(17, 0, 0), (19, 0, 0)]
    scan = rocis_convergence.rixs(parent, counts, x, **opts)
    assert ('emission_ev' in scan) == emission
    for point, count in zip(scan['points'], counts):
        exact = _separate(NH2, count)
        maps = rocis_rixs.spectrum(exact, x, **opts)
        if direct == 'level':
            _check(point, exact, maps)
        else:
            # Only the total is independent of the basis in degenerate levels.
            assert peak(point['total']-maps['total']) < 2.e-11*peak(maps['total'])


@pytest.mark.parametrize('lower_space,lower', [('core', 18), ('contracted', 9)])
def test_spin_sectors(lower_space, lower):
    kw = dict(higher=3, lower=lower, lower_space=lower_space)
    parent = _parent(CH2, **kw)
    x, y = _grids(CH2)
    opts = dict(gamma_ev=.4, fwhm_ev=.4)
    core = lower-6 if lower_space == 'core' else lower-3
    counts = [(None, 0, lower), (None, 3, 0), (14, 2, core+1), (15, 1, lower-1),
              (17, 3, core), (14, 2, core)]
    scan = rocis_convergence.rixs(parent, counts, x, y, **opts)
    *kept, empty = scan['points']
    assert 'intermediate' in empty['excluded']
    assert 'total' not in empty and empty['retained'] == (14, 2, core)
    # With 14 reference-spin excitations and two S+1 roots the only
    # core-hole level is the lowest singlet core root.
    assert len(kept[2]['intermediate']) == 1
    for point in kept:
        exact = _separate(CH2, point['retained'], lower_space=lower_space)
        _check(point, exact, rocis_rixs.spectrum(exact, x, y, **opts),
               peak(scan['reference']['total']))
    # Spin-forbidden core levels reached only through SOC are nearly dark.
    assert peak(kept[2]['total']) < 1.e-6*peak(scan['reference']['total'])
    assert scan['points'][0]['relative_l1']['total'] > 1.e-8


def test_rotated_parent_basis():
    parent = _parent(NH2, 0.)
    x, y = _grids(NH2)
    rng = np.random.default_rng(29)
    n = len(parent['energies'])
    u = np.eye(n, dtype=complex)
    for j in np.split(np.arange(n), 1+np.flatnonzero(np.diff(parent['energies']) > 1.e-10)):
        size = (len(j), len(j))
        u[np.ix_(j, j)] = np.linalg.qr(rng.normal(size=size)+1j*rng.normal(size=size))[0]
    changed = dict(parent, vectors=parent['vectors'] @ u,
                   dipoles=u.conj().T @ parent['dipoles'] @ u)
    counts = [(17, 0, 0), (19, 0, 0)]
    opts = dict(gamma_ev=.4, fwhm_ev=.3, polarization=POL, elastic=True)
    a, b = [rocis_convergence.rixs(r, counts, x, y, **opts) for r in (parent, changed)]
    for p, q in zip(a['points'], b['points']):
        for key in MAPS:
            assert peak(p[key]-q[key]) < 1.e-12*peak(p['total'])


def test_split_and_exclusion():
    parent = _parent(NH2, 0.)
    x, y = _grids(NH2)
    opts = dict(gamma_ev=.4, fwhm_ev=.3)
    scan = rocis_convergence.rixs(parent, [(12, 0, 0), (18, 0, 0)], x, y, **opts)
    assert 'intermediate and final' in scan['points'][0]['excluded']
    assert 'relative_l1' in scan['points'][1]
    # Diagnostics of the reduced space remain available for an excluded point.
    for point in scan['points']:
        assert len(point['initial_overlap']) == 2 and min(point['level_shift']) > -1.e-10
    # Create an artificial spin-free degeneracy at the cutoff.
    e = parent['root_energy'].copy()
    e[18] = e[17]+1.e-9
    split = dict(parent, root_energy=e)
    with pytest.raises(ValueError, match='splits a degenerate'):
        rocis_convergence.rixs(split, [(17, 0, 0)], x, y, complete_multiplets=False, **opts)
    point = rocis_convergence.rixs(split, [(17, 0, 0)], x, y, **opts)['points'][0]
    assert point['retained'] == (18, 0, 0)


@pytest.mark.parametrize('kw', [
    dict(gamma_ev=[.4]*10), dict(fwhm_ev=np.array([.3, .3])), dict(gamma_ev=0.),
    dict(loss_ev=[1., 0.]), dict(incident_ev=[403.]), dict(emission_ev=[380., 390.]),
    dict(complete_multiplets='no'), dict(device='tpu'), dict(direct='other'),
    dict(counts=[(17, 0)]), dict(counts=[]), dict(counts=[(21, 0, 0)]),
    dict(counts=[(17, 1, 0)]), dict(max_memory=0.), dict(elastic=1)])
def test_invalid(kw):
    opts = dict(counts=[(17, 0, 0)], incident_ev=[403., 404.], loss_ev=[1., 2.],
                gamma_ev=.4, fwhm_ev=.3)
    opts.update(kw)
    with pytest.raises(ValueError):
        rocis_convergence.rixs(_parent(NH2), **opts)


def test_parent_and_memory():
    absorption = rocis_soc.analyze(_mf(NH2[0]), 17, orbwin=NH2[1])
    with pytest.raises(ValueError, match='rocis_rixs.analyze'):
        rocis_convergence.rixs(absorption, [(17, 0, 0)], [403., 404.], [1., 2.],
                               gamma_ev=.4, fwhm_ev=.3)
    with pytest.raises(MemoryError):
        rocis_convergence.rixs(_parent(NH2), [(17, 0, 0)], [403., 404.], [1., 2.],
                               gamma_ev=.4, fwhm_ev=.3, max_memory=.01)


@pytest.mark.parametrize('system', ['nh2', 'ch2', 'ph2'])
def test_orca_root_series(system):
    from benchmarks.rocis_rixs_roots import ORCA, orca
    result = orca(system, json.loads(ORCA.read_text()), size=48)
    assert result['scf_error'] < 1.e-7
    first, *points = result['points']
    # Both programs reject the cutoff below the core band.
    assert first['orca'] == 'abort after empty window'
    assert 'intermediate' in first['free'] and 'intermediate' in first['soc']
    for p in points:
        assert p['intermediate'][0] == p['intermediate'][1] and p['final'][0] == p['final'][1]
        assert p['soc_intermediate'][0] == p['soc_intermediate'][1]
        assert max(p['root_error'], p['soc_error']) < 3.e-6
        # Printed moments limit the spin-free maps from ORCA tables.
        assert max(p['total'], p['direct']) < 1.e-3
        assert abs(p['relative_l1'][0]-p['relative_l1'][1]) < 5.e-4
    assert points[-1]['relative_l1'][1] < 1.e-12
