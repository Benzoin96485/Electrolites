"""Spin-square diagnostics require the whole physically selected eigenspace."""
import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks import radc_grad, uadc_grad, uadc_xas
from benchmarks import uadc_spin as checks
from electrolites import adc_ee, uadc_spin
from electrolites._uadc_spin import Space


@pytest.mark.parametrize('name,fit,corr,both', [
    ('valence', False, False, False), ('valence', True, False, False),
    ('nitrogen', False, False, False), ('nitrogen', True, False, True),
    ('nitrogen', False, True, False), ('nitrogen', True, True, True),
    ('unequal', False, False, True), ('unequal', True, True, False),
    ('offset', False, True, True), ('offset', True, False, False)])
def test_explicit_nested_commutators(name, fit, corr, both):
    errors = checks.tiny(name, fit, corr=corr, both=both)
    for key in ('bare', 'first', 'second', 'cross', 'eigenvalues', 'pyscf'):
        assert errors[key] < 2.e-9


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('core', [False, True])
def test_independent_singlet_and_triplet_projection(fit, core):
    result = checks.closed(fit, core)
    assert result['spin'] < 1.e-10 and result['correction'] < 1.e-10


def test_degenerate_spin_mixture():
    result = checks.dimer()
    assert_allclose(result['principal'], [0., 0., 2., 2.], atol=1.e-10, rtol=0.)


def test_full_group_covariance():
    mol = gto.M(atom='He 0 0 0; He 0 0 25', unit='Bohr', basis='6-31g', verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()
    a = adc_ee.solve(hf, 5, ncvs=2)
    last, first = uadc_spin.analyze(a, (6, 0, 5))
    assert first.indices == (0, 1) and last.indices == (4, 5, 6, 7)
    assert_allclose(last.mean, 1., atol=1.e-11)
    assert_allclose(last.excess(1), [-2., -2., 0., 0.], atol=1.e-11)
    weights, q = np.linalg.eigh(last.matrix)
    # A full rotation makes the four diagonal expectations all equal
    # to one without changing any of the principal values.
    q = q @ np.array([[1., 1., 1., 1.], [1., -1., 1., -1.],
                      [1., 1., -1., -1.], [1., -1., -1., 1.]])/2.
    rotated = a.U[:, 4:] @ q
    a.U[:, 4:] = a._adc_es.U[:, 4:] = rotated
    transformed, = uadc_spin.analyze(a, (4,))
    assert_allclose(transformed.matrix, q.T @ last.matrix @ q, atol=1.e-10)
    assert_allclose(np.diag(transformed.matrix), np.ones(4), atol=1.e-10)
    assert_allclose(transformed.eigenvalues, weights, atol=1.e-10)
    assert_allclose(a._adc_es.get_spin_square()[0][4:], 1., atol=1.e-10)


def _nh2(spin=1):
    mol = uadc_grad.radical()
    mol.spin = spin
    return adc_ee.solve(scf.UHF(mol).run(conv_tol=1.e-13), 4, ncvs=1)


@pytest.fixture(scope='module')
def radical():
    return _nh2()


def test_swap_spins(radical):
    forward, reverse = uadc_spin.analyze(radical), uadc_spin.analyze(_nh2(-1))
    for a, b in zip(forward, reverse, strict=True):
        assert_allclose(a.projection, -b.projection)
        assert_allclose(a.excess(.5), b.excess(.5), atol=1.e-9, rtol=0.)
        for key in ('bare', 'first', 'second', 'reference_s2', 'energies'):
            assert_allclose(getattr(a, key), getattr(b, key), atol=1.e-9, rtol=0.)
    # Neither a reference spin nor a vector of bare determinants suffices.
    assert abs(forward[1].mean-forward[1].reference_s2) > 1.
    assert abs(forward[1].mean-forward[1].bare[0, 0]) > .005
    assert forward[1].excess(1.5)[0] < 0.


def test_polarization_between_distinct_roots(radical):
    es = radical._adc_es
    space = Space(radical, np)
    space.amplitudes(es.t1, es.t2)
    blocks = space.neutral((0, 1, 2))
    # A direct quadratic-form check in a different orthonormal basis.
    q = np.linalg.qr(np.random.default_rng(883).normal(size=(3, 3)))[0]
    other = copy.copy(es)
    other.U = es.U[:, :3] @ q
    direct = other.get_spin_square()[0]
    assert_allclose(np.diag(q.T @ sum(blocks) @ q), direct, atol=2.e-11, rtol=0.)
    assert abs(sum(blocks)[1, 2]) > 1.e-4


def test_device_independent_operator(radical, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('external spin or density kernel was called')

    es = radical._adc_es
    monkeypatch.setattr(es, 'get_spin_square', forbidden)
    monkeypatch.setattr(es, 'make_rdm1', forbidden)
    orig = radical.U.copy()
    result, = uadc_spin.analyze(radical, [1])
    assert 2.8 < result.mean < 2.9
    assert_allclose(radical.U, orig, atol=0., rtol=0.)


@pytest.mark.parametrize('spin', [0., 1., -1.5, 1.1, np.nan, np.inf, True, None, 1.j])
def test_reject_invalid_target(radical, spin):
    group, = uadc_spin.analyze(radical, [0])
    with pytest.raises(ValueError, match='spin'):
        group.excess(spin)


@pytest.mark.parametrize('indices', [[], [1, 1], [True], [4], [-1], [0.], None])
def test_reject_incomplete_or_invalid_selection(radical, indices, monkeypatch):
    if indices is None:
        monkeypatch.setitem(radical.rank_check, 'complete', False)
    with pytest.raises(ValueError, match='window|indices'):
        uadc_spin.analyze(radical, indices)


def test_validate_frozen_orbitals_and_projection(monkeypatch):
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    a = adc_ee.solve(mf, 2, ncvs=1, frozen=((1,), (1,)))
    es = a._adc_es
    with monkeypatch.context() as m:
        orbitals = [c.copy() for c in es.mo_coeff_hf]
        orbitals[0][:, 1] = orbitals[0][:, 0]
        m.setattr(es, 'mo_coeff_hf', orbitals)
        with pytest.raises(ValueError, match='orthonormal'):
            uadc_spin.analyze(a)
    row = next(i for i in range(len(a.U)) if i not in a.configuration_indices)
    a.U[row, 0] = es.U[row, 0] = 1.e-4
    with pytest.raises(ValueError, match='outside'):
        uadc_spin.analyze(a)


def test_require_second_order_and_finite_amplitudes(radical, monkeypatch):
    es = radical._adc_es
    with monkeypatch.context() as m:
        m.setattr(es, 'approx_trans_moments', True)
        with pytest.raises(ValueError, match='approx_trans_moments'):
            uadc_spin.analyze(radical)
    with monkeypatch.context() as m:
        m.setattr(es, 't2', (es.t2[0], (None,)))
        with pytest.raises(ValueError, match='second-order doubles'):
            uadc_spin.analyze(radical)
    bad = [x.copy() for x in es.t2[1]]
    bad[1][0, 0, 0, 0] = np.nan
    monkeypatch.setattr(es, 't2', (es.t2[0], bad))
    with pytest.raises(ArithmeticError, match='nonfinite'):
        uadc_spin.analyze(radical, (0,))


@pytest.mark.parametrize('frozen', [((), ()), ((0, 6), (0, 5))])
def test_one_and_three_occupied_indices(frozen):
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    a = adc_ee.solve(mf, 4, frozen=frozen)
    ref = uadc_xas.determinants(mf, tuple(tuple(range(n)) for n in mf.nelec), nroots=4,
                                frozen=frozen, correlate_core=True,
                                include_double_core=True, configuration_vectors=True)
    exact = checks.determinant_spin(mf, ref, mf.mol.intor('int2e'), frozen, ((), ()),
                                    odd_only=True)
    native = a._adc_es.get_spin_square()[0]
    for group in uadc_spin.analyze(a, (3, 0)):
        actual = checks._odd_sector(a, group, native)
        for x, y in zip(actual, exact, strict=True):
            assert_allclose(np.diag(x), np.diag(y)[list(group.indices)], atol=1.e-10, rtol=0.)
    assert abs(sum(exact)[0, 0]) > 1.e-5


def test_wrong_parent():
    mf = radc_grad.reference(radc_grad.water())[0]
    with pytest.raises(TypeError, match='unrestricted'):
        uadc_spin.analyze(adc_ee.solve(mf, 2))


def test_batch_boundaries_preserve_groups():
    groups = ((0, 1), (5,), (2, 3, 4), (6, 7), (8,), (9, 10, 11))
    assert list(uadc_spin._batches(groups, 100)) == [list(groups[:4]), list(groups[4:])]
    assert list(uadc_spin._batches(groups, 2**21)) == [[group] for group in groups]


def test_reject_split_group_without_initial_count():
    mol = gto.M(atom='He 0 0 0; He 0 0 25', unit='Bohr', basis='6-31g', verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()
    with pytest.warns(RuntimeWarning, match='cuts a degenerate CVS'):
        a = adc_ee.solve(hf, 5, ncvs=2, verify_count=False)
    with pytest.raises(ValueError, match='complete low-energy'):
        uadc_spin.analyze(a, (4,))
