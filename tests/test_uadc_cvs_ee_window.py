"""Host neutral UHF windows, ranks, controls, and spectroscopic compatibility."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import uadc_cvs_ee_window as check
from electrolites import adc_cis_homing, adc_configurations, adc_ee, adc_ops, uadc_count

FLAGS = (False, True)
SOLVERS = ('auto', 'davidson', 'lanczos', 'rootwise')


@pytest.fixture(scope='module')
def radical():
    return check.reference()


@pytest.mark.parametrize('fit,corr,both', product(FLAGS, repeat=3))
@pytest.mark.parametrize('name', ['nonprefix', 'unequal'])
def test_independent_spin_determinants(name, fit, corr, both):
    check.tiny(name, fit, corr, both)


@pytest.mark.parametrize('fit,both', product(FLAGS, repeat=2))
def test_low_closed_shell_limit(fit, both):
    check.closed(fit, both)


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('fit', FLAGS)
def test_projected_solvers(radical, solver, fit):
    fit = check.adc_df.RI if fit else None
    ref = adc_ee.solve(radical, 5, ncvs=1, auxbasis=fit)
    a = adc_ee.solve(radical, 3, core_orbitals=((0,), (0,)), auxbasis=fit, solver=solver)
    assert a.dimension == 60 and a.rank_check['complete']
    assert a.spin_channels == ('spin-conserving',)*3
    assert_allclose(a.E, ref.E[:3], rtol=0., atol=1.e-9)
    assert_allclose(a.P, ref.P[:3], rtol=0., atol=1.e-8)
    assert_allclose(a._adc_es.guard_energies, ref.E[3:5], rtol=0., atol=1.e-9)
    assert_allclose(a.next_energy, ref.E[3], rtol=0., atol=1.e-9)
    assert not a.truncated_multiplet
    if solver != 'auto':
        assert len(getattr(a, solver+'_history')) == len(a.window_sizes)
    assert adc_ops.analyze(a, multipoles=False)['method'] == 'CVS-EE-UADC(2)'
    assert uadc_count.audit(a)['complete']
    groups = adc_configurations.analyze(a, min_amplitude=0.)
    assert len(groups) == 3
    for group in groups:
        assert group.singles+group.doubles == pytest.approx(1.)
        assert all(sum(h.index == 0 for h in c.holes) == 1 for c in group.entries)


@pytest.mark.parametrize('opts', [
    dict(ncvs=0), dict(ncvs=True), dict(ncvs=5), dict(core_orbitals=(0,)),
    dict(core_orbitals=((0,), ())), dict(core_orbitals=((0,), (0, 0))),
    dict(core_orbitals=((0,), (4,))), dict(core_orbitals=((2,), (True,))),
    dict(core_orbitals=((2,), (3,)), frozen=((1,), (3,))),
    dict(ncvs=1, frozen=1), dict(ncvs=1, core_orbitals=((0,), (0,))),
    dict(correlate_core=True), dict(include_double_core=True),
    dict(correlate_core=1, ncvs=1), dict(ncvs=1, include_double_core='yes'),
])
def test_selection_guards(radical, opts):
    with pytest.raises((TypeError, ValueError)):
        adc_ee.solve(radical, **opts)


def test_exact_space_limit(radical):
    opts = dict(core_orbitals=((0, 1), (0,)), frozen=((6,), (5,)))
    a = adc_ee.solve(radical, 1, **opts)
    with pytest.raises(ValueError, match='nroots'):
        adc_ee.solve(radical, a.dimension+1, **opts)
    with pytest.raises(ValueError, match='nroots'):
        a.kernel(a.dimension+1)
    with pytest.raises(ValueError, match='CIS indices'):
        adc_cis_homing.select(radical, (sum(map(len, a._indices[:2])),), **opts)


def test_direct_kernel_refresh(radical):
    a = adc_ee.solve(radical, 3, ncvs=1)
    stored = a.E.copy()
    a.kernel(1)
    assert a.rank_check is None
    assert a.window_sizes == (1,) and a.E.shape == (1,)
    assert_allclose(a.E[0], stored[0], atol=1.e-10, rtol=0.)
    assert_allclose(a.next_energy, stored[1], atol=1.e-10, rtol=0.)
    assert adc_configurations.analyze(a)[0].indices == (0,)
    with pytest.raises(NotImplementedError, match='restart'):
        a.kernel(1, guess=np.empty_like(a.U))
    a.frozen = ((1,), (1,))
    with pytest.raises(ValueError, match='fresh'):
        a.kernel(1)


@pytest.mark.parametrize('fit', FLAGS)
def test_target_matching(fit):
    check.adc_cis_homing.tiny('radical_core', fit, solver='davidson')


@pytest.mark.parametrize('solver', SOLVERS)
def test_degenerate_helium_and_incomplete_windows(solver):
    check.helium(solver=solver)


def test_cut_guard_and_budget():
    with pytest.warns(RuntimeWarning, match='degenerate CVS'):
        cut = check.helium(verify=False)
    with pytest.raises(ValueError, match='complete'):
        adc_configurations.analyze(cut)
    with pytest.raises(RuntimeError, match='max_roots=2'):
        check.helium(limit=2)


@pytest.mark.parametrize('fit,corr,both', [(True, False, True), (False, True, False)])
def test_one_root_derivatives(fit, corr, both):
    check.gradient(fit, corr, both)


def test_unverified_derivative_requires_buffer(radical):
    from electrolites import uadc_grad
    with pytest.raises(ValueError, match='buffer'):
        uadc_grad.kernel(adc_ee.solve(radical, 1, ncvs=1, verify_count=False))
    with pytest.raises(ValueError, match='buffer'):
        uadc_grad.kernel(adc_ee.solve(radical, 1, ncvs=1), degeneracy_tol=1.e-5)


def test_missing_converged_root_triggers_retry(radical, monkeypatch):
    from electrolites import _adc_symmetric

    ref = adc_ee.solve(radical, 2, ncvs=1)
    solve = _adc_symmetric.solve_block
    counts = []

    def omit_first(es, action, diagonal, count, *args, **kwargs):
        counts.append(count)
        if len(counts) > 1:
            return solve(es, action, diagonal, count, *args, **kwargs)
        data = solve(es, action, diagonal, count+1, *args, **kwargs)
        return tuple(x[1:] for x in data)

    monkeypatch.setattr(_adc_symmetric, 'solve_block', omit_first)
    a = adc_ee.solve(radical, 2, ncvs=1)
    assert a.window_sizes == (2, 3) and counts == [4, 5]
    assert a.rank_check['complete'] and a._adc_es.guard_energies.shape == (3,)
    assert_allclose(a.E, ref.E, atol=1.e-10, rtol=0.)
    assert_allclose(a.P, ref.P, atol=1.e-10, rtol=0.)


def test_all_correlated_limit(radical):
    """Selecting every hole and both-hole pairs gives the full valence space."""
    core = tuple(tuple(range(n)) for n in radical.nelec)
    a = adc_ee.solve(radical, 3, core_orbitals=core, correlate_core=True,
                     include_double_core=True)
    v = adc_ee.solve(radical, 3)
    assert a.dimension == len(v.U)
    assert_allclose(a.E, v.E, atol=1.e-10, rtol=0.)
    assert_allclose(a.P, v.P, atol=1.e-10, rtol=0.)
    assert_allclose(a.U @ a.U.T, v.U @ v.U.T, atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('fit', FLAGS)
def test_tracking_keeps_physical_core_under_spin_permutations(radical, fit):
    from copy import copy
    from electrolites.uadc_tracking import UADCTracker

    mf = copy(radical)
    mf.mo_coeff = radical.mo_coeff.copy()
    mf.mo_energy = radical.mo_energy.copy()
    for s, order in enumerate(([1, 0, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 6, 5])):
        phase = np.array([1., -1., 1., -1., 1., 1., -1.])
        mf.mo_coeff[s] = radical.mo_coeff[s][:, order]*phase
        mf.mo_energy[s] = radical.mo_energy[s, order]
    opts = dict(nroots=3, auxbasis=check.adc_df.RI if fit else None)
    a = adc_ee.solve(radical, ncvs=1, frozen=((2,), (1, 5)), **opts)
    b = adc_ee.solve(mf, core_orbitals=((1,), (0,)), frozen=((2,), (1, 6)), **opts)
    assert_allclose(a.E, b.E, atol=1.e-11, rtol=0.)
    assert_allclose(a.P, b.P, atol=1.e-11, rtol=0.)
    tracker = UADCTracker((0, 1), threshold=.999999)
    assert tracker.update(a).accepted
    moved = tracker.update(b)
    assert moved.accepted and moved.indices == (0, 1)
    assert_allclose(moved.scores.diagonal(), 1., atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('fit,both', product(FLAGS, repeat=2))
def test_mixed_transitions_and_rixs(fit, both):
    check.mixed(fit, both, asymmetric=True)


def test_native_dispatch_and_windows_are_separate():
    from benchmarks import uadc_cvs_ee_window_orca as native

    summary = native.audit(native.archive())
    assert summary == dict(inputs=8, normal=8, adc_windows=2, adc_roots=8, no_adc=6)


@pytest.mark.parametrize('name,value', [
    ('roots', 4), ('eom_success', True), ('adc_headers', 1), ('cis_disabled', False),
    ('mdci_sd', False), ('coupled_cluster', False), ('scf', 'RHF'), ('exit', 11),
    ('ev', [0., 0., 0., 0.]), ('final', -55.4), ('normal', False),
])
def test_reject_inconsistent_dispatch(name, value):
    from benchmarks import uadc_cvs_ee_window_orca as native

    rows = native.archive()
    rows['nh2/auto'][name] = value
    with pytest.raises(ValueError):
        native.audit(rows)
