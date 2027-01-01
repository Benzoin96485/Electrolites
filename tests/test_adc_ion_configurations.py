"""Signed physical IP/EA spin configurations, CVS and multiplet projectors."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_ion_configurations as checks
from benchmarks import adc_ion_configurations_orca as native
from benchmarks import radc_grad, radc_triplet, uadc_grad
from electrolites import adc_charged as ions
from electrolites import adc_ee, adc_ion_configurations as cfg


@pytest.mark.parametrize('uhf,sector,fit', product((False, True), ('ip', 'ea'), (False, True)))
def test_all_signed_terms(uhf, sector, fit):
    checks.tiny(uhf, sector, fit)


@pytest.mark.parametrize('uhf,fit,corr,both', product((False, True), repeat=4))
def test_cvs_projection(uhf, fit, corr, both):
    checks.tiny(uhf, 'ip', fit, core=True, corr=corr, both=both)


@pytest.mark.parametrize('sector,fit', product(('ip', 'ea'), (False, True)))
def test_spin_partners(sector, fit):
    checks.closed(sector, fit)


@pytest.fixture(scope='module')
def water():
    return radc_grad.reference(radc_grad.water())[0]


@pytest.mark.parametrize('sector', ('ip', 'ea'))
def test_labels_threshold_and_poles(water, sector):
    a = ions.solve(water, sector, 2, frozen=[0, 3])
    right, left = cfg.analyze(a, [1, 0], min_amplitude=0.)
    assert right.indices == (1,) and left.indices == (0,)
    assert left.energies == (a.E[0],) and left.sector == sector
    assert left.main > .5 and left.satellite > 0. and left.pole_strength > 1.
    assert abs(left.main - .5*left.pole_strength) > 1.e-5
    assert {x.family for x in left.entries} == ({'1h', '2h1p'} if sector == 'ip'
                                                 else {'1p', '2p1h'})
    for x in left.entries:
        assert x.spin == ('beta' if sector == 'ip' else 'alpha')
        assert x.weight == pytest.approx(x.amplitude**2)
        assert all(o.index not in (0, 3) for o in x.holes+x.particles)
    cut, = cfg.analyze(a, [0], min_amplitude=.2)
    assert cut.channels == left.channels and cut.omitted > 0.
    assert cut.entries == tuple(x for x in left.entries if abs(x.amplitude) >= .2)
    assert_allclose(cut.retained+cut.omitted, 1., atol=1.e-12)
    for side in ('particle_weights', 'hole_weights'):
        assert_allclose(getattr(cut, side), getattr(left, side), atol=1.e-13)
        assert not np.any(np.array(getattr(cut, side))[:, [0, 3]])


@pytest.mark.parametrize('uhf,sector', product((False, True), ('ip', 'ea')))
def test_orbital_phase_and_state_sign(water, uhf, sector):
    mf = uadc_grad.reference(uadc_grad.radical())[0] if uhf else water
    other = mf.copy()
    n = mf.mo_coeff.shape[-1]
    signs = np.random.default_rng(8).choice([-1., 1.], size=(2, n))
    other.mo_coeff = mf.mo_coeff*(signs[:, None, :] if uhf else signs[0])
    if not uhf:
        signs[1] = signs[0]
    a = ions.solve(mf, sector, 2)
    b = ions.solve(other, sector, 2)
    before = cfg.analyze(a, min_amplitude=1.e-7)
    after = cfg.analyze(b, min_amplitude=1.e-7)
    assert len(before) == len(after) == 2
    for x, y in zip(before, after, strict=True):
        v = {(t.holes, t.particles): t.amplitude for t in x.entries}
        w = {(t.holes, t.particles): t.amplitude*np.prod(
            [signs[int(o.spin == 'beta'), o.index] for o in t.holes+t.particles])
            for t in y.entries}
        assert v.keys() == w.keys()
        u, r = (np.array([d[k] for k in v]) for d in (v, w))
        assert_allclose(u*np.sign(u@r), r, atol=2.e-9, rtol=0.)
    a.U[:, 0] *= -1.
    a._adc_es.U[:, 0] = a.U[:, 0]
    flipped, = cfg.analyze(a, (0,), min_amplitude=1.e-7)
    assert flipped.channels == before[0].channels
    assert_allclose([t.amplitude for t in flipped.entries],
                    [-t.amplitude for t in before[0].entries], atol=1.e-14)


@pytest.mark.parametrize('spin_partners', (False, True))
def test_pi_and_partner_projectors(spin_partners):
    mf = radc_triplet.reference('lih')
    if spin_partners:
        mf = mf.to_uhf()
    a = ions.solve(mf, 'ea', 3 if spin_partners else 2, solver='lanczos')
    begin = 2 if spin_partners else 1
    g, low = cfg.analyze(a, (begin+1, 0, begin), min_amplitude=1.e-7)
    assert g.indices == tuple(range(begin, 3*begin)) and low.indices[0] == 0
    assert all(x.amplitude is None for x in g.entries)
    assert_allclose(g.main+g.satellite, 2*begin, atol=1.e-10)
    rot = np.linalg.qr(np.random.default_rng(49).normal(size=(2*begin, 2*begin)))[0]
    a.U[:, begin:] = a.U[:, begin:] @ rot
    a._adc_es.U[:, begin:] = a.U[:, begin:]
    h, = cfg.analyze(a, [begin], min_amplitude=1.e-7)
    assert_allclose(g.hole_weights, h.hole_weights, atol=1.e-12)
    assert_allclose(g.particle_weights, h.particle_weights, atol=1.e-12)
    first, second = ({(x.holes, x.particles): x.weight for x in y.entries} for y in (g, h))
    assert first.keys() == second.keys()
    assert_allclose([first[k] for k in first], [second[k] for k in first], atol=1.e-12)
    a.rank_check['complete'] = False
    with pytest.raises(ValueError, match='complete'):
        cfg.analyze(a)


@pytest.mark.parametrize('sector', ('ip', 'ea'))
def test_changed_eigenpair_even_with_converged_flags(water, sector):
    a = ions.solve(water, sector, 2)
    # Orthonormal in 2I-P but no longer energy eigenvectors.
    a.U[:] = a.U @ np.array([[.6, .8], [-.8, .6]])
    a._adc_es.U[:] = a.U
    with pytest.raises(RuntimeError, match='residual'):
        cfg.analyze(a)


def test_validation(water):
    with pytest.raises(ValueError, match='adc_charged'):
        cfg.analyze(adc_ee.solve(water, 1))
    a = ions.solve(water, 'ip', 1, frozen=[0], core_orbitals=[2])
    for indices in ([], [True], [0, 0], [-1], [1], [1.5], 0):
        with pytest.raises(ValueError, match='indices'):
            cfg.analyze(a, indices)
    for value in (-1., 1.1, True, np.nan, 1.j):
        with pytest.raises(ValueError, match='min_amplitude'):
            cfg.analyze(a, min_amplitude=value)
    a.U[0, 0] = a._adc_es.U[0, 0] = .2
    with pytest.raises(ValueError, match='CVS space'):
        cfg.analyze(a)
    a.frozen = [1]
    with pytest.raises(ValueError, match='active orbitals'):
        cfg.analyze(a)


def test_charge_and_spin_checks():
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    a = ions.solve(mf, 'ip')
    a.spin_channels = ('beta' if a.spin_channels[0] == 'alpha' else 'alpha',)
    with pytest.raises(ValueError, match='spin sector'):
        cfg.analyze(a)
    a.P = a.P+.1
    with pytest.raises(ValueError, match='pole'):
        cfg.analyze(a)
    a.P = a._adc_es.P
    a.pole_groups = ()
    with pytest.raises(ValueError, match='pole groups'):
        cfg.analyze(a)


def test_failed_jobs_supply_diagnostics_only():
    rows = native.archive()
    assert native.audit(rows) == dict(cases=16, after_rhs=13, initial_guess=3,
                                      main=52, satellites=11, usable=0)
    for label, change in [('ip/water_six', dict(tables=1)), ('ea/water_three', dict(normal=True)),
                          ('ip/lih', dict(satellites=0)), ('ea/ch2o', dict(rhs=[])),
                          ('ea/water_rootwise', dict(steps=[10]))]:
        with pytest.raises(ValueError):
            native.audit({**rows, label: {**rows[label], **change}})
