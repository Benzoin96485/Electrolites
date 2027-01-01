"""Projected neutral UHF windows on a CUDA device."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import uadc_cvs_ee_window as check
from electrolites import _adc_symmetric, adc_configurations, adc_ee, adc_ops

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(autouse=True)
def device(monkeypatch):
    calls = []
    solve = _adc_symmetric.solve_block

    def checked(es, sigma, diag, *args, **kwargs):
        assert kwargs['xp'] is cp and isinstance(diag, cp.ndarray)
        calls.append((len(diag), kwargs.get('nsingles')))
        return solve(es, sigma, diag, *args, **kwargs)

    monkeypatch.setattr(_adc_symmetric, 'solve_block', checked)
    yield calls
    assert calls


@pytest.mark.parametrize('fit,corr,both', product((False, True), repeat=3))
def test_independent_spin_determinants(fit, corr, both):
    check.tiny('nonprefix', fit, corr, both, gpu=True)


@pytest.mark.parametrize('solver', ['auto', 'davidson', 'lanczos', 'rootwise'])
def test_projected_solvers(solver, device):
    mf = check.reference()
    a = adc_ee.solve(mf, 3, ncvs=1, solver=solver, gpu=True, auxbasis=check.adc_df.RI)
    assert device[-1] == (a.dimension, 5)
    assert len(a._adc_es.guard_energies) == 2
    assert a.rank_check['complete']
    assert isinstance(a._adc_es.U, cp.ndarray)
    assert a.next_energy > a.E[-1]
    if solver != 'auto':
        assert len(getattr(a, solver+'_history')) == len(a.window_sizes)
    assert adc_ops.analyze(a, multipoles=False)['method'] == 'CVS-EE-UADC(2)'
    assert len(adc_configurations.analyze(a)) == 3
    assert_allclose(a.oscillator_strengths(), a.P, atol=1.e-11, rtol=0.)
    assert np.all(np.isfinite(a.transition_dipole()))
    a.kernel(1)
    assert a.rank_check is None and a.E.shape == (1,)


@pytest.mark.parametrize('fit', [True, False])
def test_target_matching(fit):
    check.adc_cis_homing.tiny('radical_core', fit, solver='davidson', gpu=True)


@pytest.mark.parametrize('solver', ['auto', 'davidson', 'lanczos', 'rootwise'])
def test_degenerate_helium(solver):
    check.helium(solver=solver, gpu=True)


@pytest.mark.parametrize('fit', [True, False])
def test_one_root_derivative(fit):
    check.gradient(fit, False, False, gpu=True)


@pytest.mark.parametrize('fit', [True, False])
def test_mixed_transitions_and_rixs(fit):
    check.mixed(fit, both=True, asymmetric=True, gpu=True)
