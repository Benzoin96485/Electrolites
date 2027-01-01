"""Charged spin operators and rotations involving both spin channels."""
from dataclasses import replace
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf

from benchmarks import radc_charged, radc_grad, uadc_grad
from benchmarks import uadc_ion_spin as checks
from electrolites import adc_charged, uadc_spin
from electrolites._uadc_spin import Space, charged_amplitudes


SECTORS = [('ip', False), ('ea', False), ('ip', True)]


@pytest.mark.parametrize('sector,core', SECTORS)
@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('complete', [False, True])
def test_explicit_commutators(sector, core, fit, complete):
    result = checks.tiny(sector, fit, core=core, complete=complete)
    for key in ('projection', 'bare', 'first', 'second', 'mixed', 'spin'):
        assert result[key] < 1.e-8
    if not complete:
        assert result['omitted_t2'] > 1.e-3
    assert min(result['ms']) < .1 and max(result['ms']) > .9


@pytest.mark.parametrize('corr,both', list(product((False, True), repeat=2)))
@pytest.mark.parametrize('complete', [False, True])
def test_both_core_switches(corr, both, complete):
    result = checks.tiny('ip', not both, core=True, corr=corr, both=both, complete=complete)
    assert result['spin'] < 1.e-9
    assert result['roots'] == ((35 if both else 26) if complete else 5)


@pytest.mark.parametrize('sector,core', SECTORS)
@pytest.mark.parametrize('fit', [False, True])
def test_closed_doublets(sector, core, fit):
    result = checks.closed(sector, fit, core=core)
    for name in ('spin', 'projection', 'correction'):
        assert result[name] < 1.e-11


@pytest.mark.parametrize('sector,core', SECTORS)
def test_rotate_doublet_quartet_mixture(sector, core):
    mf = radc_grad.reference(radc_grad.water())[0].to_uhf()
    a = adc_charged.solve(mf, sector, 18 if core else 24, ncvs=1 if core else None,
                          frozen=((1, 2, 3),)*2, margin=1.e-8)
    groups = uadc_spin.analyze(a)
    original = max(groups, key=lambda g: len(g.indices))
    count = len(original.indices)
    assert count in (4, 6) and np.ptp(original.energies) < 1.e-10
    assert_allclose(original.eigenvalues, [.75]*(count-2)+[3.75]*2, atol=1.e-11)
    assert_allclose(original.excess(.5), [0.]*(count-2)+[3.]*2, atol=1.e-11)
    assert abs(original.mean-(.75+6./count)) < 1.e-10
    idx = list(original.indices)
    q = np.linalg.qr(np.random.default_rng(11896).normal(size=(count, count)))[0]
    a.U[:, idx] = a._adc_es.U[:, idx] = a.U[:, idx] @ q
    transformed, = uadc_spin.analyze(a, [idx[-1], idx[0]])
    for name in ('projection', 'matrix', 'bare', 'first', 'second'):
        assert_allclose(getattr(transformed, name), q.T @ getattr(original, name) @ q,
                        atol=1.e-11, rtol=0.)
    assert set(transformed.by_projection) == {-.5, .5}
    for value in transformed.by_projection.values():
        assert_allclose(value, [.75]*(count//2-1)+[3.75], atol=1.e-11, rtol=0.)
    assert np.min(abs(np.diag(transformed.projection))) < .45
    assert np.max(abs(np.diag(transformed.matrix)-original.eigenvalues)) > .1


def test_reject_rotation_between_distinct_poles():
    mf = radc_grad.reference(radc_grad.water())[0].to_uhf()
    a = adc_charged.solve(mf, 'ip', 24, frozen=((1, 2, 3),)*2)
    # The wider count margin joins two distinct energies on this spectrum.
    original, = uadc_spin.analyze(a, [14])
    assert len(original.indices) == 6 and 1.e-6 < np.ptp(original.energies) < 2.e-6
    idx = list(original.indices)
    q = np.linalg.qr(np.random.default_rng(11896).normal(size=(6, 6)))[0]
    a.U[:, idx] = a._adc_es.U[:, idx] = a.U[:, idx] @ q
    with pytest.raises(RuntimeError, match='residual'):
        uadc_spin.analyze(a, idx)


@pytest.mark.parametrize('sector,core', SECTORS)
def test_interchange_spin_labels(sector, core):
    def radical(sign):
        mol = uadc_grad.radical()
        mol.spin = sign
        mf = scf.UHF(mol).run(conv_tol=1.e-13)
        a = adc_charged.solve(mf, sector, 4, ncvs=1 if core else None, correlate_core=not core)
        return uadc_spin.analyze(a)
    for x, y in zip(radical(1), radical(-1), strict=True):
        assert_allclose(x.projection, -y.projection, atol=1.e-10)
        for name in ('bare', 'first', 'second', 'reference_s2', 'energies'):
            assert_allclose(getattr(x, name), getattr(y, name), atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('sector,core', SECTORS)
def test_odd_interference(sector, core):
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    frozen = ((6,), (1,))
    selected = ((0,), (0,)) if core else ()
    a = adc_charged.solve(mf, sector, 4, ncvs=1 if core else None, frozen=frozen,
                          correlate_core=not core)
    ref = radc_charged.determinants(mf, sector, frozen=frozen, core=selected,
                                   correlate_core=not core, nroots=4, configuration_vectors=True)
    expected = checks.determinant_spin(mf, ref, mf.mol.intor('int2e'), frozen,
                                       selected or ((), ()), sector=sector, odd_only=True)
    space = Space(a, np)
    space.amplitudes(*charged_amplitudes(a, np))
    before = space.charged((0, 1, 2, 3))
    for name in ('mov', 'pov', 'mvo', 'pvo'):
        space.data[name] = -space.data[name]
    after = space.charged((0, 1, 2, 3))
    for x, y, target in zip(before[1:], after[1:], expected[1:], strict=True):
        assert_allclose(np.diag((x-y)*.5), np.diag(target), atol=1.e-10, rtol=0.)
    assert abs(np.diag(sum(expected[1:]))).max() > 1.e-6


@pytest.fixture(scope='module')
def ion():
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    return adc_charged.solve(mf, 'ip', 3, ncvs=1, correlate_core=False)


def test_no_extra_eigenproblem_or_mutation(ion, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected ADC diagonalization or density contraction')

    es = ion._adc_es
    monkeypatch.setattr(ion, 'kernel', forbidden)
    monkeypatch.setattr(es, 'make_rdm1', forbidden)
    before = es.t2
    other = es.U.copy()
    a, b = uadc_spin.analyze(ion, [1, 0])
    assert 1.04 < a.mean < 1.05
    assert b.excess(1.)[0] < 0.
    with pytest.raises(ValueError, match='spin'):
        b.excess(0.)
    assert before is es.t2
    assert ion.method_type == es.method_type == 'ip'
    assert_allclose(es.U, other, atol=0., rtol=0.)


def test_reject_metadata_conflicts(ion, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(ion, 'with_df', object())
        with pytest.raises(ValueError, match='fitting'):
            uadc_spin.analyze(ion)
    with monkeypatch.context() as m:
        m.setattr(ion, 'spin_channels', ('alpha',)*3)
        with pytest.raises(ValueError, match='pole counts'):
            uadc_spin.analyze(ion, [0])
    with monkeypatch.context() as m:
        m.setattr(ion, '_correlate_core', True)
        with pytest.raises(ValueError, match='amplitudes disagree'):
            uadc_spin.analyze(ion)
    with monkeypatch.context() as m:
        m.setitem(ion.rank_check, 'complete', False)
        with pytest.raises(ValueError, match='window'):
            uadc_spin.analyze(ion)
    with monkeypatch.context() as m:
        m.delattr(ion, 'pole_groups')
        with pytest.raises(ValueError, match='adc_charged'):
            uadc_spin.analyze(ion)


def test_reject_incompatible_projection(ion):
    g, = uadc_spin.analyze(ion, (0,))
    invalid = replace(g, projection=np.array([[.1]]))
    with pytest.raises(ValueError, match='projection'):
        _ = invalid.by_projection


def test_restricted_charged_rejected():
    mf = radc_grad.reference(radc_grad.water())[0]
    with pytest.raises(TypeError, match='unrestricted'):
        uadc_spin.analyze(adc_charged.solve(mf, 'ip', 2))
