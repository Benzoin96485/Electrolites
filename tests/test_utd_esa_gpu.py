"""Device checks of coupled spin response, transition densities and strengths."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.utd_esa import H3, MODELS, reference
from benchmarks.utd_population import dense
from electrolites import _td_esa, _utd_esa, ops

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def gpu_roots(xc, *, atom=H3, nroots=4):
    mf = reference(xc, atom=atom, gpu=True)
    td = mf.TDHF() if xc == 'uhf' else mf.TDDFT()
    return td.set(nstates=nroots, conv_tol=1.e-8, lindep=1.e-18, max_cycle=160).run()


@pytest.mark.parametrize('xc', MODELS)
def test_iterative_and_operators(xc):
    cpu = dense(reference(xc), False, nroots=4)
    gpu = gpu_roots(xc)
    for method in ('quadratic', 'unrelaxed'):
        a, b = [ops.transient(td, 'all', method=method, return_density=True, multipoles=True,
                              semiclassical=True, angular_points=26, block_size=512)
                for td in (cpu, gpu)]
        assert b['backend'] == 'gpu' and max(b['root_residual']) < 1.e-7
        assert np.array_equal(a['initial'], b['initial'])
        assert np.array_equal(a['final'], b['final'])
        if method == 'quadratic':
            assert max(b['response_residual']) < 1.e-9
            assert_allclose(a['pole_distance'], b['pole_distance'], atol=5.e-8)
        x, y = a['spin_transition_density'], b['spin_transition_density']
        signs = np.sign((x*y).sum(axis=(0, 2, 3)))
        assert_allclose(x, y*signs[None, :, None, None], atol=3.e-6, rtol=2.e-5)
        for key in ('spin_overlap', 'dipole', 'velocity', 'angular_momentum'):
            assert_allclose(a[key], b[key]*signs[:, None], atol=3.e-6, rtol=2.e-5, err_msg=key)
        for key in ('energy', 'f_length', 'f_velocity', 'R_length', 'R_velocity',
                    'f_second_velocity', 'f_semiclassical'):
            assert_allclose(a[key], b[key], atol=3.e-6, rtol=2.e-5, err_msg=key)


def test_coupled_kernels(monkeypatch):
    td = gpu_roots('pbe0')
    called = []

    def track(module, name):
        original = getattr(module, name)

        def check(*args, **kwargs):
            result = original(*args, **kwargs)
            arrays = result if name != 'density' else result[:1]
            if name == '_solve':
                arrays = result[:2]
            assert all(isinstance(x, cp.ndarray) for x in arrays)
            called.append(name)
            return result
        monkeypatch.setattr(module, name, check)
    for f in ('_matrices', '_kxc', 'density'):
        track(_utd_esa, f)
    track(_td_esa, '_solve')
    r = ops.transient(td, 'all', method='quadratic', return_density=True)
    assert called == ['_matrices', '_kxc', '_solve', 'density']
    assert isinstance(r['spin_transition_density'], np.ndarray)


def test_gpu_pole():
    td = gpu_roots('uhf', atom=H3.replace('H .8 ', 'H 1.01695822 '), nroots=2)
    with pytest.raises(ValueError, match='Spin-conserving'):
        ops.transient(td, method='quadratic')


@pytest.mark.parametrize('xc', ['uhf', 'pbe0', 'camb3lyp', 'tpss'])
def test_coupled_fallback(monkeypatch, xc):
    td = gpu_roots(xc)
    opts = dict(method='quadratic', return_density=True)
    fast = ops.transient(td, 'all', **opts)
    monkeypatch.setattr(_utd_esa, '_in_core', lambda *args: False)
    direct = ops.transient(td, 'all', **opts)
    assert fast['response_builder'] == 'in-core'
    assert direct['response_builder'] == 'directional'
    for key in ('spin_transition_density', 'pole_distance', 'f_length', 'f_velocity'):
        assert_allclose(fast[key], direct[key], atol=1.e-8, rtol=1.e-10, err_msg=key)


def test_uhf_device_actions(monkeypatch):
    td = gpu_roots('uhf')
    calls = []
    original = _utd_esa._integrals

    def track(*args):
        pair = original(*args)
        assert all(isinstance(x, cp.ndarray) for x in pair)
        calls.append(args[1])
        return pair

    def unexpected(*args, **kwargs):
        raise AssertionError('in-core UHF already has both AO integral maps')

    monkeypatch.setattr(_utd_esa, '_integrals', track)
    monkeypatch.setattr(td._scf, 'gen_response', unexpected)
    out = ops.transient(td, 'all', method='quadratic')
    assert calls == [0.]
    assert out['response_builder'] == 'in-core'
    assert max(out['matrix_residual']) < 1.e-11
