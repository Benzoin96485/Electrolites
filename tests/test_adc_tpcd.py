"""Velocity-gauge chiral two-photon response, origins and multiplets."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.spatial.transform import Rotation

from benchmarks import adc_tpcd as bench
from electrolites import adc_ee, adc_tpcd as tp


@pytest.fixture(scope='module')
def peroxide():
    return adc_ee.solve(bench.peroxide(), 2)


@pytest.fixture(scope='module')
def chiral():
    return adc_ee.solve(bench.radc_cvs.reference(bench.H4), 4)


@pytest.mark.parametrize('name', bench.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_determinants_and_helicity(name, fit):
    row = bench.determinants(name, fit)
    assert row['tensor'] < 1.e-8
    assert row['scaled'] < 1.e-9
    if name in ('chiral', 'peroxide', 'd3'):
        assert row['strength'] > .01
    else:
        assert row['strength'] < 1.e-7


def test_author_peroxide(peroxide):
    r = tp.analyze(peroxide)
    assert r.groups == ((0,), (1,)) and r.backend == 'cpu'
    assert r.metadata['dimension'] == 405 and r.metadata['rank_check']['complete']
    assert r.metadata['shifts'] == 2
    assert_allclose(r.photon_ev*2., [7.06194051, 8.63207026], atol=1.e-7)
    # Three separate contractions from the authors' responsefun example.
    assert_allclose(r.terms*[6., 2., -2.], [[88.06130554, 34.13970056, 2.50311968],
                                          [-55.33912568, -14.17288867, 0.]], atol=2.e-6)
    assert_allclose(r.rotatory_strength, [124.70412724, -69.51201425], atol=2.e-6)
    assert_allclose(r.strength([0., 2., 0.]), r.terms[:, 1]*2.)
    assert_allclose(r.electric, r.electric.swapaxes(1, 2), atol=1.e-14)
    assert_allclose(np.trace(r.quadrupole, axis1=1, axis2=2), 0., atol=1.e-13)


def test_origin_translation(chiral):
    a = tp.analyze(chiral)
    d = np.array([8.5, -.3, 4.])
    b = tp.analyze(chiral, origin=a.metadata['origin']+d, block_size=1, batch_size=1)
    change = np.cross(d, a.electric)
    assert np.max(abs(change)) > .1
    assert_allclose(a.electric, b.electric, atol=1.e-12)
    assert_allclose(b.magnetic, a.magnetic-.5*change, atol=1.e-12)
    assert_allclose(b.quadrupole, a.quadrupole-change, atol=1.e-12)
    assert_allclose(a.terms, b.terms, atol=1.e-10)
    assert_allclose(a.parallel, b.parallel, atol=1.e-11)


@pytest.mark.parametrize('parity', [1., -1.])
def test_rotations_and_enantiomer(chiral, parity):
    u = Rotation.from_rotvec([.4, .23, -.7]).as_matrix()
    u[0] *= parity
    xyz = chiral.mol.atom_coords(unit='Angstrom') @ u.T
    mf = bench.radc_cvs.reference([('H', x) for x in xyz])
    mf.mo_coeff[:, ::2] *= -1.
    a = tp.analyze(chiral)
    b = tp.analyze(adc_ee.solve(mf, 4))
    expected = (u @ a.electric @ u.T, parity*u @ a.magnetic @ u.T,
                parity*u @ a.quadrupole @ u.T)
    assert bench._signed(expected, (b.electric, b.magnetic, b.quadrupole)) < 1.e-7
    assert_allclose(a.parallel, b.parallel, atol=1.e-6)
    assert_allclose(a.circular, b.circular, atol=1.e-6)
    assert_allclose(a.terms*parity, b.terms, atol=1.e-6)


def test_full_intermediate_space(chiral, monkeypatch):
    a = adc_ee.solve(chiral._scf, 1)

    def forbidden(*args, **kw):
        raise AssertionError('a list of intermediate eigenstates was requested')

    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    one = tp.analyze(a)
    several = tp.analyze(chiral, [3, 0])
    assert several.groups == ((3,), (0,))
    assert one.metadata['dimension'] == 14 and len(one.energy) == 1
    assert_allclose(one.terms[0], several.terms[1], atol=1.e-10)
    assert_allclose(one.parallel[0], several.parallel[1], atol=1.e-10)


def test_rotation_and_missing_partner():
    mf, _ = bench.ap.molecule('lih')
    a = adc_ee.solve(mf, 2)
    r = tp.analyze(a)
    assert r.groups == ((0,), (1, 2)) and r.metadata['shifts'] == 2
    assert r.photon_ev.shape == (2,) and r.terms.shape == (2, 3)
    assert r.photon[1] == r.photon[2] and r.parallel[1] > .1
    assert_allclose(r.rotatory_strength, 0., atol=1.e-9)
    for q in (np.array([[.6, .8], [-.8, .6]]), np.array([[.6, .8], [.8, .6]])):
        u = copy(a)
        u._adc_es = copy(a._adc_es)
        u.U = u._adc_es.U = a.U.copy()
        u.U[:, 0] *= -1.
        u.U[:, 1:] = a.U[:, 1:] @ q
        t = tp.analyze(u, [2, 0, 1])
        assert t.groups == ((1, 2), (0,))
        for field in ('electric', 'magnetic', 'quadrupole'):
            assert_allclose(getattr(r, field)[0], -getattr(t, field)[2], atol=1.e-11)
            p = getattr(t, field)[:2].reshape(2, -1)
            m = getattr(r, field)[1:].reshape(2, -1)
            assert_allclose(p.T @ p, m.T @ m, atol=1.e-11)
        assert_allclose(r.parallel, t.parallel[::-1], atol=1.e-9)
        assert_allclose(r.terms, t.terms[::-1], atol=1.e-9)
        assert_allclose(r.circular, t.circular[::-1], atol=1.e-9)
    u.U[:, 1] = u.U[:, 2]
    with pytest.raises(ValueError, match='linearly dependent'):
        tp.analyze(u)
    with pytest.raises(ValueError, match='all degenerate'):
        tp.analyze(a, [2])
    with pytest.raises(ValueError, match='incomplete final-state'):
        tp.analyze(adc_ee.solve(mf, 2, verify_count=False))


def test_chiral_degenerate_group():
    # A true two-dimensional irrep with nonzero rotatory strength.
    a = adc_ee.solve(bench.twisted(), 1)
    r = tp.analyze(a)
    assert r.groups == ((0, 1),) and r.metadata['shifts'] == 1
    assert_allclose(r.rotatory_strength, [-189.644309], atol=1.e-5)
    old = a.U.copy()
    a.U = a._adc_es.U = old @ np.array([[.6, .8], [-.8, .6]])
    t = tp.analyze(a)
    assert_allclose(t.terms, r.terms, atol=1.e-9)
    assert_allclose(t.circular, r.circular, atol=1.e-9)
    reflected = tp.analyze(adc_ee.solve(bench.twisted(-1.), 2))
    assert_allclose(reflected.terms, -r.terms, atol=1.e-6)
    assert_allclose(reflected.parallel, r.parallel, atol=1.e-6)


def test_true_pole_even_for_zero_chirality():
    # STO-3G internuclear separation at which E_2/2 equals E_1.
    mf = bench.radc_cvs.reference('H 0 0 0; H 0 0 1.68875819036915')
    a = adc_ee.solve(mf, 2)
    assert_allclose(a.E[0], a.E[1]/2., atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError, match='ADC root'):
        tp.analyze(a, [1])


def test_sticks_and_signed_area(peroxide):
    r = tp.analyze(peroxide)
    grid = np.linspace(2., 6., 3001)
    profile = r.spectrum(grid)
    centers = profile['centers_ev']
    assert_allclose(centers, r.photon_ev)
    target = .1/np.pi/((grid[:, None]-centers)**2+.01) @ r.rotatory_strength
    assert_allclose(profile['density'], target, atol=1.e-10)
    adj = r.spectrum(2.*grid, fwhm_ev=.4, axis='transition')
    assert_allclose(adj['density'], target/2., atol=1.e-10)
    assert_allclose(adj['centers_ev'], centers*2.)
    assert profile['density'].min() < 0 < profile['density'].max()
    g = r.spectrum(grid, shape='gaussian', coefficients=[0., 1., 0.])
    assert_allclose(g['density'].sum()*(grid[1]-grid[0]), r.terms[:, 1].sum(), atol=1.e-9)
    for c in ([1., 2.], [0., 0., np.nan], [1j, 2., 3.], [True]*3):
        with pytest.raises(ValueError, match='coefficients'):
            r.strength(c)
    for kwargs in (dict(axis='loss'), dict(shape='flat'), dict(fwhm_ev=0.), dict(fwhm_ev=True)):
        with pytest.raises(ValueError):
            r.spectrum(grid, **kwargs)
    for bad in ([3., 2.], [1., np.inf], [], [[1., 2.]]):
        with pytest.raises(ValueError):
            r.spectrum(bad)


def test_vectors_and_memory(chiral):
    u = copy(chiral)
    u._adc_es = copy(chiral._adc_es)
    u.U = u._adc_es.U = chiral.U[:, [1, 0, 2, 3]]
    with pytest.raises(ValueError, match='final-state residual'):
        tp.analyze(u)
    with pytest.raises(MemoryError, match='workspace'):
        tp.analyze(chiral, max_memory=1.e-6)
    u.ncvs = 1
    with pytest.raises(ValueError, match='CVS selection'):
        tp.analyze(u)
    u._selector = 1
    u._adc_es.cvs_core_orbitals = (0,)
    with pytest.raises(NotImplementedError, match='valence'):
        tp.analyze(u)


@pytest.mark.parametrize('kwargs', [dict(indices=[]), dict(indices=[-1]), dict(indices=[1, 1]),
                                    dict(origin=[1., np.inf, 1.]), dict(batch_size=False),
                                    dict(block_size=0), dict(degeneracy_tol=1.e-10),
                                    dict(max_memory=-2.)])
def test_invalid(chiral, kwargs):
    with pytest.raises(ValueError):
        tp.analyze(chiral, **kwargs)
