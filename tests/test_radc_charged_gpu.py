"""RHF charged ADC(2) spin densities and tracking on one GPU."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

cp = pytest.importorskip('cupy')

from benchmarks.adc_df import RI, ao_fit  # noqa: E402
from benchmarks.radc_charged import bend, comparison, control, determinants, device  # noqa: E402
from benchmarks.radc_cvs import CO, WATER, reference  # noqa: E402
from electrolites import uadc_population  # noqa: E402
from electrolites.adc_gpu import RADC, UADC  # noqa: E402
from electrolites.adc_population import solve  # noqa: E402
from electrolites.adc_tracking import RADCTracker  # noqa: E402
from electrolites.radc_cvs import CVSEE, CVSIP  # noqa: E402
from electrolites.uadc_cvs import CVSIP as UnrestrictedIP  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _device():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def water():
    return reference()


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('kind,core,frozen', [('ip', (), ()), ('ea', (), (0, 6)),
                                              ('ip', (0,), ()), ('ip', (1,), (0, 6))])
def test_independent(water, kind, core, frozen, fit, monkeypatch):
    ref = determinants(water, kind, core=core, frozen=frozen,
                       eri=ao_fit(water.mol) if fit else None)
    n = 1 if frozen else 4
    p = device(water.to_gpu(), kind, core=core, frozen=frozen or None, fit=fit, nroots=n)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host or integral path')

    for name in ('make_rdm1', 'make_ref_rdm1', 'transform_integrals'):
        monkeypatch.setattr(p, name, forbidden)
    monkeypatch.setattr(p._adc_es, 'transform_integrals', forbidden)
    initial = p._adc_es.U.copy()
    for spin in ('average', 'alpha', 'beta'):
        for state in solve(p, range(n), component=spin, group_degenerate=True):
            assert isinstance(state.ground, cp.ndarray)
            assert isinstance(state.excited, cp.ndarray)
            assert isinstance(state.dyson_density, cp.ndarray)
            assert isinstance(state.ndo().occupations, cp.ndarray)
            assert max(comparison(ref, state).values()) < 1.e-8
    assert np.array_equal(p._adc_es.U, initial)


@pytest.mark.parametrize('corr,both', [(False, False), (False, True), (True, False), (True, True)])
def test_noncontiguous_core_choices(water, corr, both):
    model = dict(core=(0, 2), correlate_core=corr, include_double_core=both)
    ref = determinants(water, 'ip', eri=ao_fit(water.mol), **model)
    p = device(water, 'ip', fit=True, nroots=len(ref.energy), **model)
    assert not p.truncated_multiplet
    for st in solve(p, range(p.dimension), group_degenerate=True, component='beta'):
        assert max(comparison(ref, st).values()) < 1.e-8


@pytest.mark.parametrize('kind', ['ip', 'ea', 'cvs'])
def test_closed_shell_limit(water, kind):
    if kind == 'cvs':
        p = CVSIP(water, ncvs=1)
        q = UnrestrictedIP(water.to_uhf(), ncvs=1)
    else:
        p = RADC(water, method_type=kind, compute_properties=True)
        q = UADC(water.to_uhf(), method_type=kind, compute_properties=True)
    for solver in (p, q):
        solver.conv_tol, solver.tol_residual = 1.e-12, 1.e-9
        solver.density_fit(RI).kernel(nroots=4)
    mean, = solve(p)
    pair, = uadc_population.solve(q, (0, 1), group_degenerate=True)
    assert_allclose(mean.excitation, pair.excitation, atol=1.e-10)
    assert_allclose(mean.pole_strength, pair.pole_strength, atol=1.e-9)
    for name in ('excited', 'ground', 'dyson_density'):
        assert_allclose(getattr(mean, name).get(), getattr(pair, name).get(), atol=1.e-9)
    assert_allclose(mean.delta_occupations, pair.delta_occupations, atol=1.e-11)


def test_hirshfeld_frozen_co():
    p = device(reference(CO), 'ip', core=(1,), frozen=(0, 9), fit=True, nroots=1)
    st, = solve(p, component='beta')
    settings = dict(methods='hirshfeld', level=1, block_size=2048, spin_resolved=True)
    gpu = st.analyze(**settings)['hirshfeld']
    cpu = st.to_cpu().analyze(**settings)['hirshfeld']
    for key, value in cpu.items():
        if key != 'proatoms':
            assert_allclose(gpu[key], value, atol=1.e-8, rtol=0.)
    assert_allclose(gpu['dyson'].sum(), st.pole_strength, atol=2.e-4)
    assert_allclose(gpu['detachment']-gpu['attachment'], gpu['delta_charges'], atol=1.e-10)
    assert_allclose(gpu['dyson'], -gpu['dyson_spin'], atol=1.e-10)


@pytest.mark.parametrize('kind', ['ip', 'ea', 'cvs'])
def test_tracker_mixed_backends(water, kind):
    k = 'ip' if kind == 'cvs' else kind
    a = control(water, k, ncvs=1 if kind == 'cvs' else None)
    b = device(reference(WATER.replace('.75', '.77')), k,
               core=(0,) if kind == 'cvs' else (), fit=True)
    tracker = RADCTracker()
    tracker.update(a)
    result = tracker.update(b)
    assert result.accepted and result.index == 0 and result.scores[0, 0] > .99
    assert tracker.update(a).accepted
    b._adc_es.conv[0] = False
    with pytest.raises(RuntimeError, match='converge'):
        tracker.update(b)
    with pytest.raises(RuntimeError, match='converge'):
        solve(b)


def test_core_tracking_reject_and_retry():
    mf = reference(CO)
    a = device(mf, 'ip', core=(0,), nroots=1)
    b = device(mf, 'ip', core=(1,), nroots=1)
    t = RADCTracker()
    assert t.update(a).accepted
    rejected = t.update(b)
    assert not rejected.accepted and rejected.core_overlap < .01
    assert t.update(a).accepted
    c = device(mf, 'ip', core=(0,), correlate_core=False, nroots=1)
    with pytest.raises(ValueError, match='CVS model'):
        t.update(c)


@pytest.mark.parametrize('fit', [False, True])
def test_water_bend_crossing(fit):
    tracker = RADCTracker((1, 2))
    for angle in (60, 64):
        step = tracker.update(device(bend(angle), 'ip', fit=fit))
        assert step.accepted
    assert step.indices == (2, 1)
    assert min(step.scores[[0, 1], [2, 1]]) > .999


def test_degenerate_cut(water):
    p = CVSIP(water, ncvs=1)
    with pytest.warns(RuntimeWarning, match='degenerate'):
        p.kernel(nroots=2)
    with pytest.raises(ValueError, match='incomplete'):
        solve(p, (1,), group_degenerate=True)
    with pytest.raises(ValueError, match='complete'):
        RADCTracker().update(p)
    p.kernel(nroots=3)
    pair, = solve(p, (1, 2), group_degenerate=True)
    assert pair.index is None and pair.dyson is None
    p._adc_es.residual[1] = 1.
    with pytest.raises(RuntimeError, match='residual'):
        solve(p, (1, 2), group_degenerate=True)


@pytest.mark.parametrize('cvs', [True, False])
def test_neutral_controls(water, cvs):
    tracker = RADCTracker()
    for mf in (water, reference(WATER.replace('.75', '.77'))):
        a = CVSEE(mf, ncvs=1) if cvs else RADC(mf, method_type='ee', compute_properties=True)
        a.density_fit(RI).kernel(nroots=3)
        state, = solve(a)
        result = tracker.update(a)
        assert result.accepted and result.index == 0
        assert_allclose(result.weights[0], (state.nto().singular_values**2).sum().get()/2,
                        atol=1.e-10)
        assert state.method == ('CVS-EE-ADC(2)' if cvs else 'EE-ADC(2)')


@pytest.mark.parametrize('kwargs', [dict(compute_properties=False), dict(approx_trans_moments=True)])
def test_full_moments_required(water, kwargs):
    a = CVSIP(water, ncvs=1, **kwargs)
    a.kernel()
    with pytest.raises(ValueError, match='compute_properties'):
        solve(a)
    with pytest.raises(ValueError, match='compute_properties'):
        RADCTracker().update(a)
