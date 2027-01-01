"""Physical EE analysis in signed spin-orbital configurations."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_configurations as checks
from benchmarks import radc_triplet
from electrolites import adc_charged, adc_configurations as cfg, adc_ee


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical'])
@pytest.mark.parametrize('fit', [False, True])
def test_full_configuration_projectors(mode, fit):
    checks.tiny(mode, fit)


@pytest.mark.parametrize('mode', ['singlet_core', 'triplet_core'])
@pytest.mark.parametrize('fit,corr,both', product((False, True), repeat=3))
def test_targeted_core(mode, fit, corr, both):
    checks.tiny(mode, fit, corr=corr, both=both)


@pytest.fixture(scope='module')
def water():
    return radc_triplet.reference()


def test_threshold_applies_only_to_entries(water):
    a = adc_ee.solve(water, 3, frozen=[0, 3])
    low = cfg.analyze(a, min_amplitude=0.)
    high = cfg.analyze(a, min_amplitude=1.)
    for g, empty in zip(low, high, strict=True):
        assert g.indices == empty.indices and g.energies == empty.energies
        assert_allclose([g.retained, g.omitted, empty.retained, empty.omitted], [1., 0., 0., 1.],
                        atol=1.e-12, rtol=0.)
        assert len(g.entries) and not empty.entries
        assert g.channels == empty.channels
        for side in ('hole_weights', 'particle_weights'):
            assert_allclose(getattr(g, side), getattr(empty, side), atol=1.e-15, rtol=0.)
            assert_allclose(np.array(getattr(g, side))[:, [0, 3]], 0., atol=0., rtol=0.)
        assert_allclose([g.channels['alpha'], g.channels['aa']],
                        [g.channels['beta'], g.channels['bb']], atol=1.e-14, rtol=0.)
        assert set(x.channel for x in g.entries) == set(g.channels)
        assert all(x.amplitude**2 == pytest.approx(x.weight) for x in g.entries)
        assert all(len(x.holes) == len(x.particles) in (1, 2) for x in g.entries)
        for x in g.entries:
            assert x.holes == tuple(sorted(x.holes))
            assert x.particles == tuple(sorted(x.particles))


def test_rotation_invariance_and_missing_member():
    mf = radc_triplet.reference('lih')
    bad = adc_ee.solve(mf, 2, verify_count=False)
    with pytest.raises(ValueError, match='complete'):
        cfg.analyze(bad, (1,))
    a = adc_ee.solve(mf, 2)
    first, other = cfg.analyze(a, (2, 0, 1), min_amplitude=1.e-7)
    assert first.indices == (1, 2) and other.indices == (0,)
    assert all(x.amplitude is None for x in first.entries)
    assert_allclose(first.singles+first.doubles, 2., atol=1.e-12)
    a.U[:, 1:] = a.U[:, 1:] @ np.array([[.8, .6], [-.6, .8]])
    a._adc_es.U[:, 1:] = a.U[:, 1:]
    second, = cfg.analyze(a, (1,), min_amplitude=1.e-7)
    for side in ('hole_weights', 'particle_weights'):
        assert_allclose(getattr(first, side), getattr(second, side), atol=1.e-12, rtol=0.)
    before, after = ({(x.holes, x.particles): x.weight for x in g.entries}
                     for g in (first, second))
    assert before.keys() == after.keys()
    assert_allclose([before[k] for k in before], [after[k] for k in before], atol=1.e-13)


def test_signed_phase_and_scale(water):
    a = adc_ee.solve(water, 2)
    first, = cfg.analyze(a, (0,), min_amplitude=.02)
    a.U[:, 0] *= -1.
    a._adc_es.U[:, 0] = a.U[:, 0]
    second, = cfg.analyze(a, (0,), min_amplitude=.02)
    assert len(first.entries) > 2 and first.channels == second.channels
    for x, y in zip(first.entries, second.entries, strict=True):
        assert x.holes == y.holes and x.particles == y.particles
        assert x.amplitude == -y.amplitude and x.weight == y.weight
    a.U[:, 0] *= 2.
    a._adc_es.U[:, 0] = a.U[:, 0]
    with pytest.raises(ValueError, match='orthonormal'):
        cfg.analyze(a, (0,))


@pytest.mark.parametrize('indices', [[], [0, 0], [True], [2], [-1], [1.2], 1])
def test_bad_indices(water, indices):
    with pytest.raises(ValueError, match='indices'):
        cfg.analyze(adc_ee.solve(water, 2), indices)


@pytest.mark.parametrize('threshold', [True, -1., 1.1, np.inf, np.nan, 1.j])
def test_bad_cut(water, threshold):
    with pytest.raises(ValueError, match='min_amplitude'):
        cfg.analyze(None, min_amplitude=threshold)


def test_charged_rejected(water):
    with pytest.raises(ValueError, match='neutral'):
        cfg.analyze(adc_charged.solve(water, 'ip'))


@pytest.mark.parametrize('triplet', [False, True])
def test_frozen_labels_cannot_be_changed(water, triplet):
    a = adc_ee.solve(water, 1, frozen=[0], triplet=triplet)
    a.frozen = ([1], [1]) if triplet else [1]
    with pytest.raises(ValueError, match='active orbitals'):
        cfg.analyze(a)


def test_consistency_checks(water):
    a = adc_ee.solve(water, 1)
    a.U = -a.U
    with pytest.raises(ValueError, match='eigenvectors'):
        cfg.analyze(a)
    a.U = -a.U
    a.E[0] += .01
    with pytest.raises(ValueError, match='energies|spectrum'):
        cfg.analyze(a)


@pytest.mark.parametrize('odd', [True, False])
def test_host_residual_uses_physical_metric(odd):
    from types import SimpleNamespace
    from electrolites import adc_population
    from electrolites._radc_space import _Space

    tol = 1.e-9
    residual = np.zeros(20)
    d = residual[4:].reshape(2, 2, 2, 2)
    if odd:
        pair = np.array([[0., 1.], [-1., 0.]])
        d[:] = np.einsum('ij,ab->ijab', pair, pair)*.45*tol
    else:
        d[0, 0, 0, 0] = 1.2*tol
    es = SimpleNamespace(method_type='ee', _nocc=2, _nvir=2, tol_residual=tol,
                         gen_matvec=lambda eris: (lambda v: .5*v+residual, None),
                         transform_integrals=lambda: None,
                         U=np.eye(20)[:, :1], E=np.array([.5]))
    norm = np.linalg.norm(_Space.valence('ee', 2, 2).reduce(residual))
    assert_allclose(adc_population._root_norm(es, residual), norm, rtol=1.e-14, atol=0.)
    if odd:
        assert np.linalg.norm(residual) < tol < norm
        with pytest.raises(RuntimeError, match='residual'):
            adc_population._check_roots(es, [0])
    else:
        assert norm < tol < np.linalg.norm(residual)
        adc_population._check_roots(es, [0])


def test_full_water_window():
    cases = checks.native.archive()
    results = list(checks.molecules('water', cases))
    assert [x['identified'] for x in results] == [3, 6]


def test_native_tables():
    rows = checks.native.archive()
    assert checks.native.audit(rows) == dict(inputs=15, roots=53, singles=78, doubles=14)
    card = rows['ch2o/manual']
    assert card['doubles'][4][0][:4] == [6, 8, 6, 8]
    assert card['doubles'][7][0][:4] == [6, 9, 6, 8]
    assert abs(card['doubles'][4][0][-1]) == .109270
    assert abs(card['doubles'][7][0][-1]) == .104541


@pytest.mark.parametrize('defect', ['hole', 'particle', 'amplitude', 'duplicate', 'omitted',
                                    'convergence', 'batch', 'pair'])
def test_native_corruptions(defect):
    rows = checks.native.archive()
    row = rows['ch2o/manual']
    lines = row['doubles'][4]
    if defect == 'hole':
        lines[0][0] = 1
    if defect == 'particle':
        lines[0][1] = 38
    if defect == 'amplitude':
        lines[0][-1] = np.nan
    if defect == 'duplicate':
        lines.append(lines[0])
    if defect == 'omitted':
        row['doubles'].pop()
    if defect == 'convergence':
        row['converged'] = False
    if defect == 'batch':
        row['batches'][0]['residual'] = 1.e-5
    if defect == 'pair':
        rows['helium/a']['pair_01'] *= -1.
    with pytest.raises(ValueError):
        checks.native.audit(rows)


@pytest.mark.parametrize('name', checks.native.HELIUM)
def test_two_electron_control(name):
    row = checks.native.archive()['helium/'+name]
    checks.helium(checks.native.HELIUM[name], row=row)
