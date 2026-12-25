"""Core-hole widths that follow the character of each RIXS intermediate level."""
from functools import lru_cache

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.rocis import peak
from electrolites import _core_levels, rocis_convergence, rocis_rixs, rocis_soc

PH2 = 'P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962'
WIN = (2, 4, 5, 7, 0, 10)
MAPS = ('total', 'direct', 'interference')
GRID = np.linspace(132., 146., 31), np.linspace(-1., 15., 29)
LEVELS = {'L2': .9, 'L3': .3}


@lru_cache(None)
def _mf(atom, spin=0, charge=0, ecp=None):
    mol = gto.M(atom=atom, basis='def2-svp', ecp=ecp, spin=spin, charge=charge, verbose=0)
    return scf.ROHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9, max_cycle=150)


@lru_cache(None)
def _parent(soc=1., higher=12):
    return rocis_rixs.analyze(_mf(PH2, 1), WIN, higher=higher, soc_scale=soc,
                              complete_multiplets=True)


def _mean(values, e):
    """Average over exactly degenerate levels, as the width rule does."""
    out = np.empty_like(values)
    for first, size in zip(*rocis_rixs._groups(e)):
        out[first:first+size] = values[first:first+size].mean()
    return out


def test_table():
    w = _core_levels.WIDTHS
    assert sorted(w) == list(range(10, 93)) and all(len(row) == 9 for row in w.values())
    for z, level, value in ((10, 'K', .24), (15, 'L2', .07), (15, 'L3', .07), (26, 'L2', 1.14),
                            (26, 'L3', .41), (29, 'L3', .61), (66, 'M4', 1.065), (82, 'L2', 5.04),
                            (92, 'K', 96.3), (20, 'M2', 1.2), (33, 'M5', .06)):
        assert _core_levels.natural_width(z, level) == value
    # Transcription checks: the K and L3 widths rise strictly with Z.
    for level in ('K', 'L3'):
        k = _core_levels.COLUMNS.index(level)
        assert np.all(np.diff([w[z][k] for z in range(10, 93)]) > 0)
    for z, level in ((9, 'K'), (20, 'M4'), (10, 'L1'), (26, 'N1'), (93, 'K')):
        with pytest.raises(ValueError, match='no tabulated natural width'):
            _core_levels.natural_width(z, level)
    assert _core_levels.levels(2, 1) == ('L2', 'L3')
    with pytest.raises(ValueError, match='n=4'):
        _core_levels.levels(4, 1)


@pytest.mark.parametrize('atom,kw,window,expected', [
    ('Ca 0 0 0; H 0 0 2.0; H 0 0 -2.0', {}, (6, 8), ('Ca', 20, 3, 1, [0])),
    ('Ca 0 0 0; H 0 0 2.0; H 0 0 -2.0', {}, (2, 4), ('Ca', 20, 2, 1, [0])),
    ('Ca 0 0 0; H 0 0 2.0; H 0 0 -2.0', {}, (5, 5), ('Ca', 20, 3, 0, [0])),
    ('N 0 0 0; N 0 0 1.10', {}, (0, 1), ('N', 7, 1, 0, [0, 1])),
    ('Cl 0 0 0; Cl 0 0 2.6', dict(charge=-1, spin=1), (4, 9), ('Cl', 17, 2, 1, [0, 1])),
    (PH2, dict(spin=1), (2, 4), ('P', 15, 2, 1, [0])),
    (PH2, dict(spin=1), (1, 1), ('P', 15, 2, 0, [0]))])
def test_identify(atom, kw, window, expected):
    shell = _core_levels.identify(_mf(atom, **kw), *window)
    got = shell['element'], shell['atomic_number'], shell['n'], shell['l'], shell['atoms']
    assert got == expected
    assert shell['levels'] == _core_levels.levels(*expected[2:4])


@pytest.mark.parametrize('atom,kw,window,match', [
    ('N 0 0 0; N 0 0 1.10', {}, (0, 0), 'complete shell'),
    ('N 0 0 0; N 0 0 1.10', {}, (2, 3), 'pure s or p'),
    (PH2, dict(spin=1), (1, 4), 'pure s or p'),
    (PH2, dict(spin=1), (2, 3), 'complete shell'),
    # The def2 ECP removes 1s-3d of iodine, so the lowest s and p are 4s, 4p.
    ('H 0 0 0; I 0 0 1.61', dict(ecp='def2-svp'), (0, 0), 'n=4, l=0'),
    ('H 0 0 0; I 0 0 1.61', dict(ecp='def2-svp'), (1, 3), 'n=4, l=1')])
def test_identify_rejects(atom, kw, window, match):
    with pytest.raises(ValueError, match=match):
        _core_levels.identify(_mf(atom, **kw), *window)


def test_level_rule():
    parent = _parent()
    assert parent['core_level']['levels'] == ('L2', 'L3')
    v, e = parent['intermediate'], parent['energies']
    l2, l3 = parent['level_holes']
    np.testing.assert_allclose(l2+l3, parent['core_hole'], atol=1.e-12)
    assert min(l2.min(), l3.min()) > -1.e-10
    # The lowest core levels are two 2p3/2 and one 2p1/2 Kramers pair.
    np.testing.assert_array_less(.95, l3[v[:4]])
    np.testing.assert_array_less(.95, l2[v[4:6]])
    rule = rocis_rixs.core_widths(parent, LEVELS)
    expected = _mean(.9*l2[v]+.3*l3[v], e[v])
    np.testing.assert_allclose(rule['gamma_ev'], expected, atol=1.e-13)
    assert rule['levels'] == ('L2', 'L3') and rule['level_widths_ev'] == LEVELS
    assert rule['spread_ev'] < 1.e-10 and np.isfinite(rule['coupling'])
    same = rocis_rixs.core_widths(parent, {'L2': .5, 'L3': .5})['gamma_ev']
    np.testing.assert_allclose(same, _mean(.5*parent['core_hole'][v], e[v]), atol=1.e-13)
    natural = rocis_rixs.core_widths(parent)
    assert natural['level_widths_ev'] == {'L2': .07, 'L3': .07}
    np.testing.assert_allclose(natural['gamma_ev'], _mean(.07*parent['core_hole'][v], e[v]),
                               atol=1.e-14)
    # A rule is a per-level array chosen from the states, not from the grid.
    a = rocis_rixs.spectrum(parent, *GRID, gamma_ev=LEVELS, fwhm_ev=.3, elastic=True)
    b = rocis_rixs.spectrum(parent, *GRID, gamma_ev=rule['gamma_ev'], fwhm_ev=.3, elastic=True)
    for key in MAPS:
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_allclose(a['gamma_ev'], rule['gamma_ev'], rtol=1.e-15)
    assert a['core_widths']['level_widths_ev'] == LEVELS and b['core_widths'] is None
    c = rocis_rixs.spectrum(parent, *GRID, fwhm_ev=.3)
    assert c['core_widths']['level_widths_ev'] == {'L2': .07, 'L3': .07}


def test_rotated_levels():
    parent = _parent()
    rng = np.random.default_rng(5)
    n = len(parent['energies'])
    u = np.eye(n, dtype=complex)
    for j in np.split(np.arange(n), 1+np.flatnonzero(np.diff(parent['energies']) > 1.e-10)):
        size = (len(j), len(j))
        u[np.ix_(j, j)] = np.linalg.qr(rng.normal(size=size)+1j*rng.normal(size=size))[0]
    changed = dict(parent, vectors=parent['vectors'] @ u,
                   dipoles=u.conj().T @ parent['dipoles'] @ u)
    a, b = (rocis_rixs.core_widths(r, LEVELS) for r in (parent, changed))
    np.testing.assert_allclose(a['gamma_ev'], b['gamma_ev'], atol=1.e-13)
    c, d = (rocis_rixs.spectrum(r, *GRID, gamma_ev=LEVELS, fwhm_ev=.3) for r in (parent, changed))
    for key in MAPS:
        assert peak(c[key]-d[key]) < 1.e-12*peak(c['total'])


def test_spin_free_limit():
    parent = _parent(0., 0)
    v, e = parent['intermediate'], parent['energies']
    l2 = _mean(parent['level_holes'][0, v], e[v])
    # Without SOC every hole is shared statistically, one third 2p1/2.
    np.testing.assert_allclose(l2, _mean(parent['core_hole'][v], e[v])/3, atol=1.e-14)
    assert parent['core_spinor_energy'] is None and parent['somf_device'] is None
    rule = rocis_rixs.core_widths(parent, LEVELS)
    np.testing.assert_allclose(rule['gamma_ev'], .5*_mean(parent['core_hole'][v], e[v]),
                               atol=1.e-14)


def test_two_atom_shell():
    mf = _mf('Cl 0 0 0; Cl 0 0 2.6', spin=1, charge=-1)
    result = rocis_rixs.analyze(mf, (4, 9, 14, 16, 0, 22), soc_scale=1.)
    w = result['core_spinor_energy']
    assert np.all(w[:4] < 0) and np.all(w[4:] > 0)
    np.testing.assert_allclose(w[:4].mean()/w[4:].mean(), -2., rtol=1.e-3)
    v = result['intermediate']
    l2, l3 = result['level_holes'][:, v[:12]]
    np.testing.assert_allclose([l2.sum(), l3.sum()], [4., 8.], atol=1.e-2)
    assert rocis_rixs.core_widths(result)['level_widths_ev'] == {'L2': .11, 'L3': .11}


def test_scan():
    parent = _parent()
    n = parent['sectors'][0]['retained_roots']
    counts = [(None, 12, 0), (None, 0, 0), (n-4, 6, 0), (n-8, 12, 0), (3, 0, 0)]
    opts = dict(fwhm_ev=.37, polarization=([0., 0., 1.], [1., 0., 0.]), elastic=True)
    scan = rocis_convergence.rixs(parent, counts, *GRID, gamma_ev=LEVELS, **opts)
    reference = rocis_rixs.spectrum(parent, *GRID, gamma_ev=LEVELS, **opts)
    np.testing.assert_array_equal(scan['reference_gamma_ev'], reference['gamma_ev'])
    assert scan['gamma_ev'] == LEVELS and scan['level_widths_ev'] == LEVELS
    assert 'excluded' in scan['points'][-1]
    for point in scan['points'][:-1]:
        retained = point['retained']
        exact = rocis_rixs.analyze(_mf(PH2, 1), WIN, retained[0], higher=retained[1],
                                   soc_scale=1., complete_multiplets=True)
        maps = rocis_rixs.spectrum(exact, *GRID, gamma_ev=LEVELS, **opts)
        np.testing.assert_allclose(point['gamma_ev'], maps['gamma_ev'], atol=1.e-12)
        assert point['width_spread_ev'] < 1.e-10 and np.isfinite(point['width_coupling'])
        for key in MAPS:
            assert peak(point[key]-maps[key]) < 5.e-11*peak(maps['total'])
    # The complete cutoff reproduces the parent levels and widths.
    np.testing.assert_allclose(scan['points'][0]['gamma_ev'], reference['gamma_ev'], atol=1.e-13)
    natural = rocis_convergence.rixs(parent, counts[:2], *GRID, fwhm_ev=.37)
    assert natural['level_widths_ev'] == {'L2': .07, 'L3': .07}


def test_invalid():
    parent = _parent()
    for widths, match in (({'L3': .3}, 'exactly the levels'), ({'L2': -1., 'L3': .3}, 'positive'),
                          ({'L2': True, 'L3': .3}, 'positive'), ('free', "'natural'")):
        with pytest.raises(ValueError, match=match):
            rocis_rixs.core_widths(parent, widths)
        with pytest.raises(ValueError, match=match):
            rocis_convergence.rixs(parent, [(None, 0, 0)], *GRID, gamma_ev=widths, fwhm_ev=.3)
    with pytest.raises(ValueError, match='set by the RIXS core window'):
        rocis_rixs.analyze(_mf(PH2, 1), WIN, core_shell=(3, 1))
    for shell in ((3, 2), (0, 1), (3., 1)):
        with pytest.raises(ValueError, match='core_shell'):
            rocis_soc.analyze(_mf(PH2, 1), 4, orbwin=(2, 4, 0, 10), core_shell=shell)
    # Mixed 2s and 2p donors have no single core level: numbers still work.
    mixed = rocis_rixs.analyze(_mf(PH2, 1), (1, 4, 5, 7, 0, 10))
    assert 'pure s or p' in mixed['core_level']['error'] and 'level_holes' not in mixed
    assert rocis_rixs.spectrum(mixed, *GRID, gamma_ev=.4, fwhm_ev=.3)['core_widths'] is None
    with pytest.raises(ValueError, match='no core-level width rule'):
        rocis_rixs.spectrum(mixed, *GRID, fwhm_ev=.3)
    # First-row K edges are outside the tabulated range.
    nh2 = rocis_rixs.analyze(_mf('N 0 0 0; H 0 1 0; H 0 0 1', 1), (0, 0, 1, 3, 0, 6))
    with pytest.raises(ValueError, match='Z=7 K'):
        rocis_rixs.spectrum(nh2, *GRID, fwhm_ev=.3)
