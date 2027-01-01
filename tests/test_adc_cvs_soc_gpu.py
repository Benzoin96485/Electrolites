"""GPU neutral core, rank checks, one-body densities and molecular SOMF."""
from copy import copy

import pytest
from numpy.testing import assert_allclose

from benchmarks.adc_cvs_soc import P_SHELL, angular, reference, shell, solve
from benchmarks.adc_soc import explicit
from electrolites import (adc_ee, adc_ic, adc_ops, adc_soc, radc_grad, somf, uadc_grad)

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def water():
    return reference()


@pytest.mark.parametrize('fit,both,corr', [(False, False, False), (True, True, True)])
def test_core_device_and_derivatives(water, fit, both, corr, monkeypatch):
    projection = dict(core_orbitals=(1, 3), correlate_core=corr, include_double_core=both)
    frozen = (0, 6)
    u, v, host = solve(water, 2, False, frozen, fit, **projection)
    control = host.mix(somf_device='cpu')
    derivatives = [m.kernel(a) for m, a in ((radc_grad, u), (uadc_grad, v))]

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU diagonalization or exact two-electron SOMF')

    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    monkeypatch.setattr(somf, '_jk_p1vxp1', forbidden)
    s, t, data = solve(water, 2, True, frozen, fit, **projection)
    assert isinstance(s.t2[0], cp.ndarray) and isinstance(t.t2[0][0], cp.ndarray)
    assert all(isinstance(x, cp.ndarray) for x in
               (data._ss, data._tt, data._ts_spin, data._tt_spin))
    for a, module, ref in zip((s, t), (radc_grad, uadc_grad), derivatives, strict=True):
        assert a.rank_check['counts']['backend'] == 'gpu'
        assert a.rank_check['complete'] and a.rank_check['counts']['cvs']
        g = module.kernel(a)
        assert g.sector == 'CVS-EE' and g.backend == 'gpu'
        assert_allclose(g.gradient, ref.gradient, atol=1.e-8, rtol=0.)
        assert_allclose(g.dipole, ref.dipole, atol=1.e-8, rtol=0.)
        with pytest.raises(NotImplementedError, match='valence'):
            adc_ic.blocks(a, (0,))
    assert explicit(water, data, frozen, fit, **projection)['density'] < 1.e-9
    device = data.mix(somf_device='gpu')
    assert device.metadata['somf_device'] == 'gpu'
    assert_allclose(device.energies, control.energies, atol=2.e-10, rtol=0.)
    assert_allclose(device.grouped()['f_length'], control.grouped()['f_length'], atol=1.e-9)
    with pytest.raises(ValueError, match='backend'):
        adc_soc.densities(u, t)


def test_angular_shell():
    mf = reference(basis='6-31g', atom='Ar 0 0 0')
    s, t, data = solve(mf, 1, True, shell(mf), False, core_orbitals=P_SHELL)
    assert s.window_sizes == t.window_sizes == (1, 3)
    assert angular(mf, data)['strength'] < 1.e-10
    assert angular(mf, data, one_electron=True)['energy'] < 1.e-10
    assert s.transition_dipole().shape == (3, 3)
    assert_allclose(adc_ops.analyze(s, group_degenerate=True)['f_length'], s.P.sum(), atol=1.e-10)


def test_trimmed_window_preserves_dipoles():
    # With all holes and both switches the LiH valence spectrum is recovered.
    # Six roots split a pair. The nine-root retry must publish only seven.
    mf = reference('lih')
    opts = dict(ncvs=2, include_double_core=True, correlate_core=True)
    s = adc_ee.solve(mf, 6, gpu=True, **opts)
    ref = adc_ee.solve(mf, 8, **opts)
    assert s.window_sizes == (6, 9) and len(s.E) == 7
    assert s.transition_dipole().shape == (7, 3)
    assert_allclose(s.next_energy, ref.E[7], atol=1.e-10, rtol=0.)
    # Sum over the degenerate pair before comparing the two orbital frames.
    assert_allclose(s.single_weights()[:, 5:].sum(axis=1),
                    ref.single_weights()[:, 5:7].sum(axis=1), atol=1.e-9, rtol=0.)
    assert_allclose(s.oscillator_strengths(polarization=[0., 0., 1.]),
                    2*s.E*s.transition_dipole()[:, 2]**2, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('fit', [False, True])
def test_recheck_device_cvs(water, fit):
    opts = dict(gpu=True, auxbasis='cc-pvdz-ri' if fit else None)
    s, t = (adc_ee.solve(water, 2, triplet=x, ncvs=1, **opts) for x in (False, True))
    with pytest.raises(ValueError, match='CVS and valence'):
        adc_soc.mix(s, adc_ee.solve(water, 2, triplet=True, **opts), verify_count=False)
    with pytest.raises(ValueError, match='same CVS'):
        adc_soc.mix(s, adc_ee.solve(water, 2, triplet=True, core_orbitals=(2,), **opts))
    for a in (s, t):
        old = a._adc_es.E
        a._adc_es.E = old.copy()
        a._adc_es.E[0] += 1.e-4
        with pytest.raises(RuntimeError, match='residual'):
            adc_soc.densities(s, t, verify_count=False)
        a._adc_es.E = old
    bad = copy(s)
    bad._adc_es = copy(s._adc_es)
    bad._adc_es.U = s.U.copy()
    bad._adc_es.U[s._nvir, 0] = .01
    with pytest.raises(ValueError, match='outside'):
        adc_soc.densities(bad, t, verify_count=False)
