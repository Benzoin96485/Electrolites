"""CUDA mixed CVS/valence controls with full ordered densities."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.adc_core_valence import determinant_errors, valence, water
from benchmarks.adc_esa import ORIGIN, errors
from benchmarks.adc_ops import reference, solver
from benchmarks.radc_cvs import reference as rhf
from electrolites import adc_ops

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('charge', [0, 1])
@pytest.mark.parametrize('fit', [False, True])
def test_external_core(charge, fit):
    # Use a separate native CVS solver, with independent MO signs and
    # density fitting when requested. Include a frozen virtual orbital.
    mf = reference(charge)
    spectators = (2, 3, 4, 5, 6, 11)
    core = (0, 1)
    a = valence(mf, core+spectators, gpu=True, fit=fit)
    other = copy(mf)
    other.mo_coeff = mf.mo_coeff.copy()
    other.mo_coeff[..., 1::2] *= -1.
    if charge:
        other.mo_coeff[1, :, ::3] *= -1.
    b = solver(other, gpu=True, fit=fit, core=core, frozen=spectators, include_double_core=True)
    x = adc_ops.core_valence(a, b, 'all', return_density=True, origin=ORIGIN,
                              multipoles=True, semiclassical=True)
    assert x['backend'] == 'gpu'
    delta = determinant_errors(mf, x, spectators, fit=fit)
    assert max(delta.values()) < 1.e-6, delta
    y = adc_ops.core_valence(a, b, 'all', direction='emission', return_density=True)
    assert_allclose(x['spin_transition_density'], y['spin_transition_density'].swapaxes(-2, -1),
                    atol=1.e-12)
    assert_allclose(x['f_velocity'], y['f_velocity'], atol=1.e-13)
    assert_allclose(x['R_velocity'], adc_ops.core_valence(
        a, b, 'all', origin=(.7, -.9, .1), multipoles=True)['R_velocity'], atol=1.e-12)


@pytest.mark.parametrize('charge', [0, 1])
def test_backend_and_fit_guards(charge):
    mf = reference(charge)
    frozen = tuple(range(7))
    core = (0, 1)
    selected = (core, core) if charge else core
    a = valence(mf, frozen, gpu=True)
    b = adc_ops.core_states(a, selected)
    cpu = valence(mf, frozen)
    ref = adc_ops.core_states(cpu, selected)
    x = adc_ops.core_valence(a, b, 'all', return_density=True, semiclassical=True, multipoles=True)
    y = adc_ops.core_valence(cpu, ref, 'all', return_density=True, semiclassical=True, multipoles=True)
    delta = errors(x, {k: y[k] for k in ('energy', 'transition_density', 'dipole', 'velocity',
                                          'f_semiclassical', 'R_semiclassical')})
    assert max(delta.values()) < 1.e-7
    with pytest.raises(ValueError, match='backend'):
        adc_ops.core_valence(a, ref)
    with pytest.raises(ValueError, match='backend'):
        adc_ops.core_valence(cpu, b)
    for fit, correlate in ((True, False), (False, True)):
        c = solver(mf, gpu=True, fit=fit, core=core, frozen=frozen[2:], correlate_core=correlate)
        with pytest.raises(ValueError, match='fit' if fit else 'correlate_core'):
            adc_ops.core_valence(a, c)


def test_degenerate_groups_and_buffer():
    a = solver(rhf('Li 0 0 0; H 0 0 1.6'), 4, gpu=True, frozen=(0,))
    with pytest.warns(RuntimeWarning, match='degenerate'):
        b = adc_ops.core_states(a, (0,), 2)
    with pytest.raises(ValueError, match='incomplete'):
        adc_ops.core_valence(a, b, group_degenerate=True)
    c = adc_ops.core_states(a, (0,), 4)
    x = adc_ops.core_valence(a, c, 1, group_degenerate=True)
    y = adc_ops.core_valence(a, c, 0, direction='emission', group_degenerate=True)
    i, j = np.flatnonzero(x['final'] == 0)[0], np.flatnonzero(y['final'] == 1)[0]
    assert x['initial_groups'][i] == y['final_groups'][j] == (1, 2)
    assert_allclose(2*x['f_length_tensor'][i], y['f_length_tensor'][j], atol=1.e-13)


def test_water():
    gpu, cpu = water(True), water(False)
    for key in ('f_length', 'f_velocity', 'f_semiclassical', 'absorption_ev', 'xes_ev'):
        assert_allclose(gpu[key], cpu[key], atol=1.e-9, rtol=0.)
    assert_allclose(gpu['rate_length_s'], cpu['rate_length_s'], rtol=1.e-6, atol=1.e-6)
