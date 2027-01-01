"""Signed orbital MCD response, including genuine doubles poles."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from benchmarks import adc_mcd_b as bench, adc_polarizability as ap, radc_cvs
from electrolites import adc_ee, adc_mcd_b as mcd, adc_ops


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=ap.WATER, unit='Bohr', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9)
    return adc_ee.solve(mf, 5)


@pytest.mark.parametrize('name', bench.tpa.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_full_determinant_and_field(name, fit):
    r = bench.determinants(name, fit)
    assert max(r['ground'], r['excited']) < 1.e-9
    assert r['finite'] < 1.e-8


def test_gator_reference_and_sign(water):
    r = mcd.analyze(water, origin=[0., 0., 0.])
    b = [-.40880986947725, -.00000303623413118, 1.31591559180255, -.48357552883637, -1.612652907686]
    assert_allclose(r.b_term, b, atol=1.e-10, rtol=0.)
    assert_allclose(r.f_length, water.P, atol=1.e-13)
    assert r.backend == 'cpu' and r.metadata['dimension'] == 65
    assert r.df_length_per_tesla[0] > 0. and r.df_length_per_tesla[2] < 0.
    assert r.overlap.max() < 1.e-12
    assert r.ground_residual < 1.e-12
    assert min(abs(r.ground_mixing)) > 1.e-8


def test_resonant_doubles_kept(water):
    a = adc_ee.solve(water._scf, 65)
    r = mcd.analyze(a, origin=[0., 0., 0.], block_size=1)
    assert r.retained_doubles.sum() == 12
    assert np.array_equal(np.flatnonzero(r.retained_doubles), [12, 19, 31, 46, 48, 49, 53])
    assert r.projected_residual.max() < 1.e-10 and r.overlap.max() < 1.e-10
    ref = bench.operators(water._scf, (), False, np.zeros(3))
    g, e = bench.sos(r.groups, *ref)
    assert_allclose(r.ground_mixing, g, atol=1.e-9, rtol=0.)
    assert_allclose(r.excited_mixing, e, atol=1.e-9, rtol=0.)
    same = mcd.analyze(a, [49, 0, 31], origin=[0., 0., 0.], batch_size=1)
    assert_allclose(same.b_term, r.b_term[[49, 0, 31]], atol=1.e-10)


def test_odd_source_dual(water):
    a = adc_ee.solve(water._scf, 65)
    es = a._adc_es
    probe = np.random.default_rng(28).normal(size=(3, 7, 7))
    probe -= probe.swapaxes(1, 2).copy()
    f, d = mcd.ap._vertex(es, es.mo_coeff.T @ probe @ es.mo_coeff, antisymmetric=True)
    dm = adc_ops._density(a, es, np, True, range(len(a.E)))
    n = es._nocc*es._nvir
    v = a.U[n:].T.reshape(len(a.E), es._nocc, es._nocc, es._nvir, es._nvir)
    actual = a.U[:n].T @ f+mcd._metric(v).reshape(len(a.E), -1) @ d.reshape(-1, 3)
    assert_allclose(actual, np.einsum('npq,xpq->nx', dm, probe), atol=2.e-12)


def test_no_elimination_control(water, monkeypatch):
    ref = mcd.analyze(water)
    monkeypatch.setattr(mcd, '_KEEP_GAP', np.inf)
    # Keep every independent double including self-pairs and exchanges.
    r = mcd.analyze(water, block_size=1)
    assert (r.retained_doubles == 55).all()
    assert r.metadata['retained_mb'] > 0.
    assert_allclose(r.b_term, ref.b_term, atol=1.e-11, rtol=0.)
    with pytest.raises(MemoryError, match='retained doubles'):
        mcd.analyze(water, max_memory=ref.metadata['workspace_mb']+.001)


def test_gauge_origin_and_axes(water):
    ref = mcd.analyze(water)
    point = np.array([.72, .47, -1.03])
    t = mcd.analyze(water, origin=point)
    assert np.linalg.norm(t.b_term-ref.b_term) > .01
    assert_allclose(t.f_length, ref.f_length, atol=1.e-11)
    # Translate the molecule and the gauge point together and rotate both.
    rot = Rotation.from_rotvec([.45, -.73, .23]).as_matrix()
    shift = np.array([-.77, 1.41, -.85])
    xyz = water.mol.atom_coords() @ rot.T+shift
    mf = radc_cvs.reference([(water.mol.atom_symbol(i), x*nist.BOHR) for i, x in enumerate(xyz)])
    mf.mo_coeff[:, ::2] *= -1.
    u = mcd.analyze(adc_ee.solve(mf, 5), origin=rot @ point+shift)
    assert_allclose(t.b_term, u.b_term, rtol=2.e-6, atol=1.e-7)


def test_multiplet_and_phase():
    mf = ap.molecule('lih')[0]
    a = adc_ee.solve(mf, 2)
    r = mcd.analyze(a)
    assert r.groups == ((0,), (1, 2)) and len(r.b_term) == 2
    assert_allclose(r.f_length, [a.P[0], a.P[1:].sum()])
    u = copy(a)
    u._adc_es = copy(a._adc_es)
    u.U = u._adc_es.U = a.U.copy()
    u.U[:, 0] *= -1.
    u.U[:, 1:] = a.U[:, 1:] @ np.array([[.6, .8], [-.8, .6]])
    t = mcd.analyze(u)
    for key in ('ground_mixing', 'excited_mixing', 'f_length'):
        assert_allclose(getattr(r, key), getattr(t, key), atol=1.e-11, rtol=0.)
    with pytest.raises(ValueError, match='all degenerate'):
        mcd.analyze(a, [1])
    with pytest.raises(ValueError, match='incomplete final-state'):
        mcd.analyze(adc_ee.solve(mf, 2, verify_count=False))


def test_spectrum_areas(water):
    r = mcd.analyze(water)
    grid = np.linspace(5., 30., 6001)
    plus = r.spectrum(grid, field=3.)
    minus = r.spectrum(grid, field=-3.)
    assert_allclose(plus['delta_epsilon'], -minus['delta_epsilon'])
    assert_allclose(plus['epsilon'], minus['epsilon'])
    assert_allclose(np.trapezoid(plus['absorption'], grid), np.sum(r.f_length))
    assert_allclose(np.trapezoid(plus['mcd'], grid), 3.*np.sum(r.df_length_per_tesla))
    assert_allclose(r.spectrum(grid, field=0.)['mcd'], 0.)
    for field in (True, np.inf, 1j):
        with pytest.raises(ValueError, match='field'):
            r.spectrum(grid, field=field)


@pytest.mark.parametrize('bad', [dict(indices=[]), dict(indices=[0, 0]), dict(max_memory=-1.),
                                 dict(batch_size=0), dict(degeneracy_tol=np.inf),
                                 dict(origin=[np.nan, 0., 0.]), dict(block_size=True)])
def test_invalid_parameters(water, bad):
    with pytest.raises(ValueError):
        mcd.analyze(water, **bad)


def test_memory_and_reference(water):
    with pytest.raises(MemoryError, match='workspace'):
        mcd.analyze(water, max_memory=.001)
    with pytest.raises(TypeError, match='restricted'):
        mcd.analyze(adc_ee.solve(water._scf.to_uhf(), 2))
    with pytest.raises(NotImplementedError, match='valence'):
        mcd.analyze(adc_ee.solve(water._scf, 2, ncvs=1))
