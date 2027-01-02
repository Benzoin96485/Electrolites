"""RIXS maps in smaller orbital windows, against separate calculations and ORCA."""
from functools import lru_cache
import json

import numpy as np
import pytest
from pyscf import dft, gto

from benchmarks.rocis import peak
from benchmarks.rocis_rixs_windows import ORCA, SERIES, orca
from electrolites import rocis, rocis_convergence, rocis_rixs, rocis_soc
from electrolites._rocis_space import space
from tests.test_rocis_rixs_roots import CH2, MAPS, NH2, POL, _grids, _mf

OPTS = dict(gamma_ev=.4, fwhm_ev=.4)


def _all(mf, window, lower_space=None):
    """Counts that keep every root of each sector."""
    n = {k: space(mf.mo_occ, window, None, k, np.inf, lower_space)['ncsf']
         for k in ((1, -1) if lower_space else (1,)) if k < 0 or (mf.mo_occ[:window[5]+1] == 0).any()}
    out = dict(higher=n.get(1, 0), lower=n.get(-1, 0))
    return dict(out, lower_space=lower_space) if lower_space else out


@lru_cache(None)
def _parent(name, window, lower_space=None, soc=1., temperature=10.):
    mf = _mf(name)
    return rocis_rixs.analyze(mf, window, soc_scale=soc, temperature=temperature,
                              complete_multiplets=True, **_all(mf, window, lower_space))


def _check(point, exact, maps, tol=2.e-11):
    np.testing.assert_allclose(point['energies']-point['ground_shift'], exact['energies'],
                               atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(point['root_energy'][:len(exact['sectors'][0]['coeff'])],
                               exact['root_energy'][:len(exact['sectors'][0]['coeff'])],
                               atol=2.e-12, rtol=0.)
    for key in ('populations', 'core_hole'):
        np.testing.assert_allclose(point[key], exact[key], atol=1.e-9)
    for key in ('intermediate', 'inelastic'):
        np.testing.assert_array_equal(point[key], exact[key])
    for key in MAPS:
        assert peak(point[key]-maps[key]) < tol*peak(maps['total'])


@pytest.mark.parametrize('case,window,lower_space,windows', [
    (NH2, (0, 0, 1, 3, 0, 10), None, [(0, 0, 1, 3, 0, 10), (0, 0, 1, 3, 0, 6), (0, 0, 2, 3, 0, 8),
                                      (0, 0, 3, 3, 0, 4), (0, 0, 1, 2, 5, 8)]),
    # The second donors include the singly occupied orbital.
    (NH2, (0, 0, 1, 4, 0, 8), None, [(0, 0, 1, 3, 0, 8), (0, 0, 2, 4, 4, 7), (0, 0, 4, 4, 5, 6)]),
    (CH2, (0, 0, 1, 2, 0, 8), 'core', [(0, 0, 1, 2, 0, 5), (0, 0, 2, 2, 0, 7)]),
    (CH2, (0, 0, 1, 2, 0, 8), 'contracted', [(0, 0, 1, 2, 0, 5), (0, 0, 2, 2, 0, 7)]),
])
def test_matches_separate_solves(case, window, lower_space, windows, monkeypatch):
    parent = _parent(case[0], window, lower_space)
    mf = _mf(case[0])
    x, y = _grids(case)
    exact = [rocis_rixs.analyze(mf, w, soc_scale=1., complete_multiplets=True,
                                **_all(mf, w, lower_space)) for w in windows]
    monkeypatch.setattr(rocis, '_prepare', lambda *a, **kw: pytest.fail('rebuilt CI'))
    monkeypatch.setattr(rocis_soc, '_integrals', lambda *a: pytest.fail('rebuilt SOC'))
    scan = rocis_convergence.rixs_windows(parent, windows, x, y, **OPTS)
    for w, point, ref in zip(windows, scan['points'], exact):
        assert point['window'] == w and point['ground_shift'] > -1.e-12
        _check(point, ref, rocis_rixs.spectrum(ref, x, y, **OPTS))
        assert (point['relative_l1']['total'] < 1.e-11) == (w == window)
        gap = point['edge_gap']
        assert gap is None or gap > 1.e-4


@pytest.mark.parametrize('soc,temperature,extra', [
    (0., 10., dict(gamma_ev={'K': .5})), (1., 0., dict(gamma_ev={'K': .3}, elastic=True)),
    (1., 300., dict(polarization=POL, emission_ev=np.linspace(370., 405., 43)))])
def test_options_and_root_counts(soc, temperature, extra):
    window, small = (0, 0, 1, 3, 0, 8), (0, 0, 2, 3, 0, 6)
    mf = _mf(NH2[0])
    parent = _parent(NH2[0], window, None, soc, temperature)
    x, y = _grids(NH2)
    axis = {} if 'emission_ev' in extra else dict(loss_ev=y)
    opts = {**OPTS, **axis, **extra}
    n = space(mf.mo_occ, small, None, 0, np.inf, None)['ncsf']-1
    count = (n-2, 2, 0)
    scan = rocis_convergence.rixs_windows(parent, [small, window], x, counts=[count, (None, 0, 0)],
                                          **opts)
    for w, c, point in zip((small, window), (count, (None, 0, 0)), scan['points']):
        ref = rocis_rixs.analyze(mf, w, c[0], higher=c[1], soc_scale=soc, temperature=temperature,
                                 complete_multiplets=True)
        maps = rocis_rixs.spectrum(ref, x, **opts)
        _check(point, ref, maps)
        if isinstance(opts['gamma_ev'], (str, dict)):
            np.testing.assert_allclose(point['gamma_ev'], maps['gamma_ev'], atol=1.e-10)
    # The full window with a root cutoff is the root scan. Threaded BLAS gives
    # differences of 1e-12 to 1e-11 from run to run.
    roots = rocis_convergence.rixs(parent, [(None, 0, 0)], x, **opts)['points'][0]
    assert peak(roots['total']-scan['points'][1]['total']) < 1.e-10*peak(roots['total'])


def test_dft_rocis():
    mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617', spin=1, basis='def2-svp', verbose=0)
    mf = dft.ROKS(mol, xc='B3LYP5')
    mf.grids.level = 1
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
    x, y = _grids(NH2)
    window, small = (0, 0, 1, 3, 0, 9), (0, 0, 2, 3, 0, 7)
    kw = dict(soc_scale=1., complete_multiplets=True, dftcis='default')
    parent = rocis_rixs.analyze(mf, window, **_all(mf, window), **kw)
    point, = rocis_convergence.rixs_windows(parent, [small], x-10., y, **OPTS)['points']
    ref = rocis_rixs.analyze(mf, small, **_all(mf, small), **kw)
    _check(point, ref, rocis_rixs.spectrum(ref, x-10., y, **OPTS))


def test_split_orbitals_are_reported():
    """Rotating a degenerate pair changes a window that splits it, and only that one."""
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', charge=1, spin=2, basis='def2-svp', verbose=0)
    from pyscf import scf
    mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    e = mf.mo_energy
    k = next(j for j in range(int(np.sum(mf.mo_occ > 0)), len(e)-1) if e[j+1]-e[j] < 1.e-8)
    window = (0, 0, 1, 2, 0, k+2)
    windows = [(0, 0, 1, 2, 0, k), (0, 0, 1, 2, 0, k+1)]
    x, y = np.linspace(520., 570., 41), np.linspace(-1., 60., 43)
    maps = []
    for angle in (0., .5):
        c = mf.mo_coeff.copy()
        pair = c[:, k:k+2] @ [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        # Break the axis with a fixed polarization so that orientation shows.
        rot = mf.copy()
        rot.mo_coeff = np.hstack((c[:, :k], pair, c[:, k+2:]))
        parent = rocis_rixs.analyze(rot, window, complete_multiplets=True)
        scan = rocis_convergence.rixs_windows(
            parent, windows, x, y, polarization=([1., 0., 0.], [1., 0., 0.]), **OPTS)
        assert scan['points'][0]['edge_gap'] < 1.e-8 < 1.e-4 < scan['points'][1]['edge_gap']
        maps.append([p['total'] for p in scan['points']])
    change = [peak(a-b)/peak(b) for a, b in zip(*maps)]
    assert change[1] < 1.e-8 < 1.e-3 < change[0]


def test_exclusions_and_errors():
    parent = _parent(NH2[0], (0, 0, 1, 3, 0, 8))
    x, y = _grids(NH2)

    def scan(windows, source=parent, **kw):
        return rocis_convergence.rixs_windows(source, windows, x, y, **{**OPTS, **kw})

    small = (0, 0, 2, 3, 0, 6)
    point, = scan([small], counts=(3, 0, 0))['points']
    assert 'intermediate' in point['excluded'] and 'total' not in point
    for bad, match in [((0, 0, 1, 3, 0, 9), 'not inside'), ((1, 1, 2, 3, 0, 8), 'core donors'),
                       ((0, 0, 1, 3, 0, 99), 'bounds')]:
        with pytest.raises(ValueError, match=match):
            scan([small, bad])
    with pytest.raises(ValueError, match='six-index'):
        scan(small)
    with pytest.raises(ValueError, match='one for each'):
        scan([small], counts=[(3, 0, 0), (4, 0, 0)])
    with pytest.raises(ValueError, match='only'):
        scan([small], counts=(500, 0, 0))
    with pytest.raises(ValueError, match='absent'):
        scan([small], counts=(None, 0, 1))
    with pytest.raises(MemoryError):
        scan([small], max_memory=.1)
    mf = _mf(NH2[0])
    cut = rocis_rixs.analyze(mf, (0, 0, 1, 3, 0, 6), 18, complete_multiplets=True)
    with pytest.raises(ValueError, match='all roots'):
        scan([(0, 0, 2, 3, 0, 6)], cut)
    pno = rocis_rixs.analyze(mf, (0, 0, 1, 3, 0, 10), pno=rocis.CorePNO(atoms=(0,), cutoff=1.e-9))
    with pytest.raises(NotImplementedError, match='PNO'):
        scan([small], pno)


@pytest.mark.parametrize('system', list(SERIES))
def test_orca_series(system):
    out = orca(system, json.loads(ORCA.read_text()))
    assert out['scf_error'] < 1.e-8
    for point in out['points']:
        for key in ('intermediate', 'final', 'soc_intermediate'):
            assert point[key][0] == point[key][1]
        assert point['root_error'] < 3.e-6 and point['soc_error'] < 3.e-6
        assert max(point['total'], point['direct']) < 5.e-4
        assert abs(np.subtract(*point['relative_l1'])) < 1.e-4
