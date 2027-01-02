"""Finite-field input guards, state invariance and independent MCD controls."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data import nist

from benchmarks import adc_mcd_field as bench
from electrolites import adc_ee, adc_mcd_b, adc_ops, mcd


def _solve(mf, n, **options):
    return tuple(adc_ee.solve(mf, n, triplet=t, **options) for t in (False, True))


@pytest.fixture(scope='module')
def roots():
    return _solve(bench.soc.reference(), 3)


@pytest.mark.parametrize('name', bench.CASES)
def test_determinants(name):
    case = bench.determinants(name)
    assert case['df_max'] > 1.e-7


def test_angular_momentum():
    assert bench.argon()['transitions'] == 72


@pytest.mark.parametrize('core', [False, True])
def test_zero_soc_and_zero_field(core):
    mf = bench.soc.reference()
    s, t = _solve(mf, 2, **(dict(ncvs=1) if core else {}))
    z = np.zeros((3, mf.mol.nao, mf.mol.nao))
    model = mcd.from_adc(s, t, integrals=z)
    assert model.metadata['verified_count'] and model.metadata['method'] == 'supplied'
    assert model.metadata['source'] == 'adc' and model.metadata['convention'] == 'ISR'
    assert ('core_orbitals' in model.metadata) == core
    ref = adc_ops.analyze(s, multipoles=False)
    r = mcd.analyze(model, 0., angular_points=6)
    hits = abs(r['energy'][0, :, None]-s.E) < 1.e-9
    assert (hits.sum(axis=0) == 1).all()
    for key in ('length', 'velocity'):
        powder = r['weights'] @ r['f_'+key]
        assert_allclose(powder[hits.argmax(axis=0)], ref['f_'+key], atol=1.e-12)
        assert_allclose(powder[~hits.any(axis=1)], 0., atol=1.e-16)
        assert_allclose(r['df_'+key], 0., atol=1.e-15)
    # Isolated nondegenerate triplets acquire the exact electron spin splitting.
    b = 2.
    mu = nist.BOHR_MAGNETON/nist.HARTREE2J
    field = mcd.analyze(model, b, direction=[.2, .5, -.6])
    for parent in t.E:
        levels = field['levels'][0]
        sub = levels[abs(levels-parent) < 1.e-5]
        assert len(sub) == 3
        assert_allclose(np.diff(sub), nist.G_ELECTRON*mu*b, atol=1.e-13, rtol=0.)


def test_full_window_derivative():
    mf = bench.soc.reference()
    short = adc_ee.solve(mf, 5)
    full = adc_ee.solve(mf, 65)
    t = adc_ee.solve(mf, 1, triplet=True)
    ref = adc_mcd_b.analyze(short, origin=np.zeros(3))
    assert_allclose(bench._slope(full, t, short.E), ref.df_length_per_tesla,
                    atol=2.e-12, rtol=0.)
    error = bench._slope(short, t, short.E)-ref.df_length_per_tesla
    assert max(abs(error)) > 1.e-7


def test_spin_and_field_reversal(roots):
    model = mcd.from_adc(*roots, method='1e', origin='mass')
    assert model.metadata['method'] == '1e'
    d = np.array([1., -3., .5])
    thermal = dict(ninitial=len(model.energies), temperature=40000.)
    first = mcd.analyze(model, 20., direction=d, **thermal)
    second = mcd.analyze(model, -20., direction=d, **thermal)
    assert_allclose(first['levels'], second['levels'], atol=1.e-13)
    assert_allclose(first['populations'], second['populations'], atol=1.e-13)
    for key in ('length', 'velocity'):
        assert_allclose(first['f_'+key], second['f_'+key], atol=1.e-10)
        assert_allclose(first['df_'+key], -second['df_'+key], atol=1.e-10)
    m = [model.magnetic_response(300., b*d).moment_mu_b for b in (-2., 2.)]
    assert_allclose(m[0], -m[1], atol=1.e-11)
    assert np.linalg.norm(m[0]) > 1.e-8


def test_chiral_wave():
    s, t = _solve(bench.soc.reference(atom=bench.H4), 3)
    model = mcd.from_adc(s, t, mean_field='mp2')
    grid = np.linspace(1., 48., 1700)
    curves = {}
    for b in (0., 5., -5.):
        r = mcd.analyze(model, b, semiclassical=True)
        curves[b] = mcd.spectrum(r, grid, gauge='semiclassical')
    natural = curves[0.]['cd']
    assert max(abs(natural)) > 1.e-7 and not curves[0.]['mcd'].any()
    for b in (-5., 5.):
        assert_allclose(curves[b]['natural_cd'], natural, atol=1.e-12)
        assert_allclose(curves[b]['mcd'], curves[b]['cd']-natural, atol=1.e-12)
    assert max(abs(curves[5.]['mcd'])) > 1.e-6
    assert max(abs(curves[-5.]['mcd']+curves[5.]['mcd'])) < 1.e-7


def _transform(parent, rotation):
    q = copy(parent)
    es = q._adc_es = copy(parent._adc_es)
    q.U = es.U = es.U @ rotation

    def change(x):
        return np.einsum('ij,iab->jab', rotation, x)

    q.X = es.X = (tuple(map(change, es.X)) if hasattr(es, 'triplet_dimension')
                  else change(es.X))
    return q


@pytest.mark.parametrize('triplet', [False, True])
def test_degenerate_rotation(triplet):
    mf = bench.soc.reference('ammonia' if triplet else 'lih')
    parents = list(_solve(mf, 2 if triplet else 6, frozen=int(triplet)))

    def spectrum():
        model = mcd.from_adc(*parents, mean_field='average')
        r = mcd.analyze(model, -5., semiclassical=True, direction=[1., 2., -4.])
        grid = np.linspace(0., 35., 1401)
        return [mcd.spectrum(r, grid, gauge=g) for g in ('length', 'velocity', 'semiclassical')]

    first = spectrum()
    a = parents[int(triplet)]
    assert abs(a.E[-1]-a.E[-2]) < 1.e-9
    rot = np.eye(len(a.E))
    rot[0, 0] = -1.
    rot[-2:, -2:] = [[.6, -.8], [.8, .6]]
    parents[int(triplet)] = _transform(a, rot)
    for ref, got in zip(first, spectrum(), strict=True):
        for key in ('absorption', 'mcd', 'natural_cd'):
            assert_allclose(got[key], ref[key], atol=1.e-9, rtol=0.)


def test_guards(roots):
    s, t = roots
    with pytest.raises(TypeError, match='restricted singlets'):
        mcd.from_adc(t, s)
    with pytest.raises(TypeError, match='verify_count'):
        mcd.from_adc(s, t, verify_count='yes')
    with pytest.raises(ValueError, match='CVS'):
        mcd.from_adc(adc_ee.solve(s._scf, 2, ncvs=1), t)
    z = np.ones((3, s.mol.nao, s.mol.nao))
    with pytest.raises(ValueError, match='antisymmetric'):
        mcd.from_adc(s, t, integrals=z)
    with pytest.raises(ValueError, match='SOMF'):
        mcd.from_adc(s, t, integrals=0.*z, method='1e')
    for origin in ([0., 1., np.inf], [1j, 2, 3], [1, 2], 'bad'):
        with pytest.raises(ValueError, match='origin'):
            mcd.from_adc(s, t, origin=origin)
