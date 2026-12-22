"""RIXS with the whole core-hole width operator between intermediate levels."""
import numpy as np
import pytest

from benchmarks.rocis import peak
from benchmarks.rocis_rixs_mixing import solve, width_operator
from electrolites import rocis_convergence, rocis_rixs
from tests.test_rocis_rixs_widths import GRID, LEVELS, MAPS, PH2, WIN, _mf, _parent

WIDE = {'L2': 2., 'L3': .2}
POL = np.array([[1., 0., 0.], [0., .6, .8j]])
OPTS = dict(fwhm_ev=.3, mix_widths=True)


@pytest.mark.parametrize('widths', [LEVELS, WIDE])
@pytest.mark.parametrize('options', [{}, dict(elastic=True), dict(polarization=POL),
                                     dict(emission=True)])
def test_linear_solves(widths, options):
    parent, (x, y) = _parent(), GRID
    emission, pol = options.get('emission', False), options.get('polarization')
    elastic = options.get('elastic', False)
    y = np.linspace(118., 146., 33) if emission else y
    axis = {'emission_ev' if emission else 'loss_ev': y}
    a = rocis_rixs.spectrum(parent, x, **axis, gamma_ev=widths, elastic=elastic,
                            polarization=pol, **OPTS)
    exact = solve(parent, x, y, widths, .3, emission=emission, elastic=elastic, pol=pol)
    assert peak(a['total']-exact) < 1.e-11*peak(exact)
    np.testing.assert_allclose(a['total'], a['direct']+a['interference'], atol=1.e-13*peak(exact))
    b = rocis_rixs.spectrum(parent, x, **axis, gamma_ev=widths, elastic=elastic,
                            polarization=pol, fwhm_ev=.3)
    assert b['poles'] is None and peak(a['total']-b['total']) > 1.e-2*peak(exact)
    np.testing.assert_array_equal(a['gamma_ev'], b['gamma_ev'])


def test_poles():
    parent = _parent()
    s = rocis_rixs.spectrum(parent, *GRID, gamma_ev=WIDE, **OPTS)['poles']
    v, e = parent['intermediate'], parent['energies']
    g = width_operator(parent, WIDE)
    # Trace and bounds of the width operator are preserved.
    from pyscf.data.nist import HARTREE2EV
    np.testing.assert_allclose(s['energy_ev'].sum(), e[v].sum()*HARTREE2EV, rtol=1.e-12)
    np.testing.assert_allclose(s['fwhm_ev'].sum(), np.trace(g).real*HARTREE2EV, rtol=1.e-12)
    assert .19 < s['fwhm_ev'].min() and s['fwhm_ev'].max() < 2.+1.e-9
    assert 1.5 < s['condition'] < 100.


def test_direct_from_projectors():
    """The direct term sums the squared residue of every group of equal poles."""
    parent, (x, y) = _parent(), GRID
    out = rocis_rixs.spectrum(parent, x, y, gamma_ev=WIDE, **OPTS)
    e, p, v, f, d = (parent[k] for k in ('energies', 'populations', 'intermediate',
                                         'inelastic', 'dipoles'))
    import scipy.linalg
    from pyscf.data.nist import ALPHA, HARTREE2EV
    z, left, right = scipy.linalg.eig(np.diag(e[v])-.5j*width_operator(parent, WIDE), left=True)
    groups, rest = [], set(range(len(z)))
    while rest:
        k = min(rest)
        groups.append([j for j in rest if abs(z[j]-z[k]) < 1.e-9])
        rest -= set(groups[-1])
    assert {len(g) for g in groups} == {2}  # Kramers pairs
    inc, loss, w = x/HARTREE2EV, y/HARTREE2EV, .3/HARTREE2EV
    ref = np.zeros((len(x), len(y)))
    for i in np.flatnonzero(p):
        profile = w/(((e[f]-e[i])[:, None]-loss)**2+.25*w*w)
        for g in groups:
            lh = left[:, g].conj().T
            residue = right[:, g] @ np.linalg.solve(lh @ right[:, g], lh)
            t = d[:, f[:, None], v] @ residue @ d[:, v, i].T
            line = (abs(t)**2).sum(axis=(0, 2)) @ profile
            ref += p[i]*line/abs(z[g].mean()-e[i]-inc[:, None])**2
    ref *= 8*np.pi/9*ALPHA**4*inc[:, None]*(inc[:, None]-loss)**3
    assert peak(out['direct']-ref) < 1.e-10*peak(ref)


def test_no_mixing_limit():
    # Statistical shares without SOC leave a multiple of the core-hole number.
    # Only its weak mixing with valence configurations is not diagonal.
    parent = _parent(0., 0)
    a, b = (rocis_rixs.spectrum(parent, *GRID, gamma_ev=WIDE, fwhm_ev=.3, mix_widths=mix)
            for mix in (True, False))
    assert abs(a['poles']['condition']-1.) < 1.e-7
    for key in MAPS:
        assert peak(a[key]-b[key]) < 1.e-5*peak(b['total'])
    exact = solve(parent, *GRID, WIDE, .3)
    assert peak(a['total']-exact) < 1.e-11*peak(exact)


def test_scans():
    x, y = GRID
    mf, parent = _mf(PH2, 1), _parent()
    n = parent['sectors'][0]['retained_roots']
    opts = dict(gamma_ev=WIDE, elastic=True, **OPTS)
    scan = rocis_convergence.rixs(parent, [(None, 12, 0), (n-8, 6, 0)], x, y, **opts)
    windows = [(2, 4, 6, 7, 0, 10), (2, 4, 5, 7, 0, 9)]
    full = rocis_rixs.analyze(mf, WIN, higher=12, soc_scale=1., complete_multiplets=True)
    small = rocis_convergence.rixs_windows(full, windows, x, y, **opts)
    cases = [(scan['points'][1], WIN)]+[(p, p['window']) for p in small['points']]
    for point, window in cases:
        roots = point['retained'][0]
        ref = rocis_rixs.analyze(mf, window, roots, higher=point['retained'][1],
                                 soc_scale=1., complete_multiplets=True)
        maps = rocis_rixs.spectrum(ref, x, y, **opts)
        np.testing.assert_allclose(point['poles']['condition'], maps['poles']['condition'],
                                   rtol=1.e-8)
        for key in MAPS:
            assert peak(point[key]-maps[key]) < 1.e-10*peak(maps['total'])
    assert scan['mix_widths'] and scan['points'][0]['relative_l1']['total'] < 1.e-11
    assert scan['reference_poles']['condition'] > 1.5


def test_coalescing_poles():
    """Two levels split by gap with an off-diagonal width b coalesce at gap = b."""
    from pyscf.data.nist import HARTREE2EV
    b = .1
    g = np.array([[.5, b], [b, .5]])

    def poles(gap):
        return rocis_rixs._decaying(g, np.array([10., 10.+gap/HARTREE2EV]))

    for gap in (.2, .11, .1001):
        np.testing.assert_allclose(poles(gap)['condition'], gap/np.sqrt(gap**2-b**2), rtol=1.e-6)
    # Inside, equal positions carry two widths and must stay separate poles.
    p = poles(.05)
    assert list(p['sizes']) == [1, 1] and np.ptp(p['z'].real) < 1.e-12
    np.testing.assert_allclose(np.ptp(p['z'].imag)*HARTREE2EV, np.sqrt(b**2-.05**2), rtol=1.e-9)
    k = np.diag([10., 10.+.05/HARTREE2EV])-.5j*g/HARTREE2EV
    np.testing.assert_allclose((p['right']*p['z']) @ p['left'], k, atol=1.e-13)
    with pytest.raises(FloatingPointError, match='coalescing'):
        poles(b)


def test_invalid():
    parent = _parent()
    for call in (lambda **kw: rocis_rixs.spectrum(parent, *GRID, fwhm_ev=.3, **kw),
                 lambda **kw: rocis_convergence.rixs(parent, [(None, 0, 0)], *GRID, fwhm_ev=.3,
                                                     **kw)):
        with pytest.raises(ValueError, match='needs core-level widths'):
            call(gamma_ev=.4, mix_widths=True)
        with pytest.raises(ValueError, match="direct='level'"):
            call(direct='state', mix_widths=True)
        with pytest.raises(ValueError, match='boolean'):
            call(mix_widths=1)
