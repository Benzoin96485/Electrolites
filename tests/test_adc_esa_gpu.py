"""CUDA and explicit determinant checks for EE-ADC(2) state-to-state spectra."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.adc_esa import ORIGIN, determinant_errors, errors, ordered
from benchmarks.adc_ops import real_space, reference, solver
from benchmarks.radc_cvs import reference as rhf
from electrolites import _adc_esa, adc_ops

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('charge', [0, 1])
@pytest.mark.parametrize('core', [(), (0, 1)])
@pytest.mark.parametrize('fit', [False, True])
def test_determinants(charge, core, fit):
    mf = reference(charge)
    frozen = tuple(range(2, 7) if core else range(5))
    opts = dict(core=core, frozen=frozen, fit=fit)
    p = solver(mf, nroots=4, gpu=True, **opts)
    x = adc_ops.transient(p, 'all', origin=ORIGIN, return_density=True, semiclassical=True)
    assert x['backend'] == 'gpu' and len(x['energy']) == 6
    delta, _ = determinant_errors(mf, x, **opts)
    assert max(delta.values()) < 1.e-6, delta
    reverse = adc_ops.transition_density(p, x['final'][0], x['initial'][0])
    assert_allclose(x['transition_density'][0], reverse.T, atol=1.e-12)
    if core and not fit:
        # The nearest two core states expose cancellation in a direct
        # small-k derivative integral, even for converged ADC roots.
        assert 0. < x['energy'][0] < 5.e-4
        grid = real_space(mf.mol, x['energy'][0], x['transition_density'][0], x['origin'])
        assert_allclose(x['R_semiclassical'][0], grid['R_semiclassical'], atol=2.e-9, rtol=0.)


@pytest.mark.parametrize('charge', [0, 1])
def test_correlated_core(charge):
    mf = reference(charge)
    opts = dict(core=(0, 1), frozen=tuple(range(2, 7)),
                correlate_core=True, include_double_core=True)
    p = solver(mf, nroots=4, gpu=True, **opts)
    d = adc_ops.transition_density(p, 1, 3, spin_resolved=True)
    ref = ordered(mf, [(1, 3)], 4, **opts).state_pairs[:, 0]
    assert_allclose(d, np.sign((d*ref).sum())*ref, atol=1.e-7)


@pytest.mark.parametrize('charge', [0, 1])
def test_device_path(charge, monkeypatch):
    mf = reference(charge)
    host, device = [solver(mf, nroots=4, gpu=gpu) for gpu in (False, True)]
    opts = dict(semiclassical=True, angular_points=26, origin=ORIGIN, return_density=True)
    cpu = adc_ops.transient(host, 'all', **opts)
    seen = []

    def track(name):
        previous = getattr(_adc_esa, name)

        def checked(*args, **kwargs):
            values = previous(*args, **kwargs)
            if name == '_pair':
                assert all(isinstance(x, cp.ndarray) for x in values)
            else:
                assert isinstance(values, cp.ndarray)
            seen.append(name)
            return values
        monkeypatch.setattr(_adc_esa, name, checked)

    for key in ('_adjoint', '_pair', 'densities'):
        track(key)
    gpu = adc_ops.transient(device, 'all', **opts)
    assert seen.count('_pair') == 6 and seen.count('_adjoint') >= 6
    assert seen[-1] == 'densities'
    assert isinstance(gpu['transition_density'], np.ndarray)
    keys = ('transition_density', 'dipole', 'velocity', 'angular_momentum',
            'quadrupole_length', 'quadrupole_velocity', 'energy', 'f_semiclassical',
            'f_second_velocity', 'f_second_length', 'f_velocity', 'f_length',
            'R_semiclassical', 'R_velocity', 'R_length', 'df_semiclassical')
    delta = errors(gpu, {k: cpu[k] for k in keys})
    assert max(delta.values()) < 3.e-7, delta


@pytest.mark.parametrize('unrestricted', [False, True])
def test_degenerate_subspaces(unrestricted):
    mf = rhf('Li 0 0 0; H 0 0 1.6', '6-31g')
    if unrestricted:
        mf = mf.to_uhf()
    opts = dict(group_degenerate=True, semiclassical=True, angular_points=26)
    samples = [solver(mf, nroots=8 if unrestricted else 6, gpu=gpu) for gpu in (False, True)]
    x, y = [adc_ops.transient(p, 'all', **opts) for p in samples]
    for k in ('initial_groups', 'final_groups'):
        assert x[k] == y[k]
        assert any(len(g) > 1 for g in x[k])
    for k in ('energy', 'f_length', 'f_velocity', 'f_semiclassical',
              'f_length_tensor', 'f_velocity_tensor', 'f_adjusted'):
        assert_allclose(x[k], y[k], atol=1.e-7, rtol=0.)
