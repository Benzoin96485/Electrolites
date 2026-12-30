"""A100 contractions for valence and core EE-ADC(2) optical properties."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

cp = pytest.importorskip('cupy')

from benchmarks.adc_ops import (conventional_blocks, determinant_lines, direct, errors,  # noqa: E402
                                host_pairs, reference, solver)
from benchmarks.radc_cvs import CO, reference as rhf  # noqa: E402
from electrolites import adc_ops, ops  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module', params=[0, 1], ids=['RHF', 'UHF'])
def peroxide(request):
    return reference(request.param)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('core', [(), (0, 1)])
def test_frozen_determinants(peroxide, fit, core, monkeypatch):
    frozen = tuple(range(2, 7) if core else range(5))
    opts = dict(core=core, frozen=frozen, fit=fit)
    energy, dm = determinant_lines(peroxide, **opts)
    a = solver(peroxide, gpu=True, **opts)
    raw = ops._plane_wave

    def device(mol, energy, density, points, xp, **kwargs):
        assert xp is cp
        assert isinstance(density(0), cp.ndarray)
        return raw(mol, energy, density, points, xp, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError('the device analysis must use stored ADC moments')

    monkeypatch.setattr(ops, '_plane_wave', device)
    monkeypatch.setattr(a._adc_es, 'transform_integrals', forbidden, raising=False)
    result = adc_ops.analyze(a, origin=[.2, .3, -.5], semiclassical=True)
    assert result['backend'] == 'gpu'
    assert result['method'].startswith('CVS-') == bool(core)
    ref = direct(peroxide.mol, energy, dm, result['origin'])
    assert max(errors(result, ref).values()) < 1.e-7
    assert_allclose(result['f_length'], a._adc_es.P if not peroxide.mol.spin else a.P,
                    atol=1.e-11)
    if core:
        assert_allclose(result['dipole'], -a.transition_dipole(), atol=1.e-10, rtol=0.)
        direction = [.1, -.65, .2]
        assert_allclose(adc_ops.polarized(result, direction),
                        a.oscillator_strengths(polarization=direction), atol=1.e-11)
    bigger = adc_ops.analyze(a, (0,), origin='charge', semiclassical=True,
                             multipoles=False, angular_points=302)
    for key in ('f_velocity', 'f_semiclassical'):
        assert_allclose(bigger[key], result[key][:1], atol=1.e-10, rtol=0.)
    # The cation's 0.053 Eh line has k < 4e-4. The 1/k^3 helicity
    # formula spreads by 2.4e-10 across CPU grids with 14–974 points.
    assert_allclose(bigger['R_semiclassical'], result['R_semiclassical'][:1],
                    atol=5.e-10, rtol=0.)


@pytest.mark.parametrize('corr,both', [(False, True), (True, False), (True, True)])
def test_noncontiguous_core_model(peroxide, corr, both):
    opts = dict(core=(0, 2), frozen=(1, 3, 4, 5, 6), correlate_core=corr,
                include_double_core=both, fit=True)
    e, dm = determinant_lines(peroxide, **opts)
    a = solver(peroxide, gpu=True, **opts)
    lines = adc_ops.analyze(a, semiclassical=True)
    ref = direct(peroxide.mol, e, dm, lines['origin'])
    assert max(errors(lines, ref).values()) < 1.e-7


@pytest.mark.parametrize('fit', [False, True])
def test_enantiomers(peroxide, fit):
    other = reference(peroxide.mol.charge, rotation=np.diag([1., -1., 1.]))
    x, y = [adc_ops.analyze(solver(mf, gpu=True, fit=fit), semiclassical=True)
            for mf in (peroxide, other)]
    for key in ('f_length', 'f_velocity', 'f_adjusted', 'f_second_velocity', 'f_semiclassical'):
        assert_allclose(x[key], y[key], atol=1.e-8, rtol=0.)
    for key in ('R_length', 'R_velocity', 'R_semiclassical', 'df_semiclassical'):
        assert_allclose(x[key], -y[key], atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('core', [(), (0, 1)])
def test_closed_shell_limit(core):
    mf = reference()
    a = solver(mf, nroots=2, gpu=True, fit=True, core=core)
    b = solver(mf.to_uhf(), nroots=8, gpu=True, fit=True, core=core)
    x = adc_ops.analyze(a, semiclassical=True)
    y = adc_ops.analyze(b, semiclassical=True)
    for i, e in enumerate(x['energy']):
        j = np.argmin(abs(y['energy']-e))
        for key in ('energy', 'f_length', 'f_velocity', 'f_semiclassical',
                    'R_length', 'R_velocity', 'R_semiclassical'):
            assert_allclose(x[key][i], y[key][j], atol=2.e-8, rtol=0.)
    # Spin-forbidden transitions must cancel coherently between spin channels.
    dark = np.where(y['f_length'] < 1.e-14)[0]
    assert len(dark)
    for key in ('f_velocity', 'R_length', 'R_velocity', 'R_semiclassical'):
        assert_allclose(y[key][dark], 0., atol=1.e-13)


def test_degenerate_cvs_group():
    mf = rhf(CO)
    with pytest.warns(RuntimeWarning, match='degenerate CVS'):
        a = solver(mf, 1, gpu=True, core=(0,))
    with pytest.raises(ValueError, match='incomplete'):
        adc_ops.analyze(a, group_degenerate=True)
    a.kernel(nroots=2)
    result = adc_ops.analyze(a, group_degenerate=True, semiclassical=True)
    assert result['groups'] == ((0, 1),)
    assert_allclose(result['f_length'], sum(a.P), atol=1.e-11)
    assert_allclose(result['R_semiclassical'], 0., atol=1.e-10)
    score = adc_ops.polarized(result, [0., 1., 0.])
    assert_allclose(score, 1.5*result['f_length'], atol=1.e-10)


def test_conventional_host_pairs():
    """Independent conventional route for the 188-AO control."""
    mf = reference()
    a = solver(mf, gpu=True, frozen=(0, 1, 11))
    left = adc_ops.analyze(a, semiclassical=True)
    blocks = conventional_blocks(a, cp.asarray(host_pairs(mf)), cp)
    a.kernel(nroots=3, eris=blocks)
    right = adc_ops.analyze(a, semiclassical=True)
    for key in ('energy', 'R_length', 'R_velocity', 'R_semiclassical',
                'f_length', 'f_velocity', 'f_semiclassical'):
        assert_allclose(left[key], right[key], atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('options', [dict(approx_trans_moments=True),
                                     dict(compute_properties=False)])
def test_reject_approximate(peroxide, options):
    a = solver(peroxide, nroots=2, gpu=True, **options)
    with pytest.raises(ValueError, match='compute_properties'):
        adc_ops.analyze(a)


def test_reject_unconverged(peroxide):
    a = solver(peroxide, gpu=True)
    a._adc_es.conv[1] = False
    with pytest.raises(RuntimeError, match='converge'):
        adc_ops.analyze(a, (1,))
    result = adc_ops.analyze(a, (0,))
    assert len(result['energy']) == 1
