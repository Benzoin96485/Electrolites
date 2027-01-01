"""Verify that physical hard locking and all actions stay on CUDA."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from benchmarks import adc_df, radc_cvs, radc_grad, radc_triplet, radc_triplet_cvs, uadc_grad
from benchmarks import adc_ee as determinant
from electrolites import _adc_rootwise as rw
from electrolites import adc_ee

cp = pytest.importorskip('cupy')
METHODS = ['davidson', 'lanczos']


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture
def device_search(monkeypatch):
    solve = rw._search
    called = []

    def checked(sigma, diag, order, storage, images, index, controls, tol, rng, xp):
        assert xp is cp
        assert all(isinstance(x, cp.ndarray) for x in (diag, order, storage, images))
        called.append(index)

        def action(x):
            assert isinstance(x, cp.ndarray)
            image = sigma(x)
            assert isinstance(image, cp.ndarray)
            return image

        return solve(action, diag, order, storage, images, index, controls, tol, rng, xp)

    monkeypatch.setattr(rw, '_search', checked)
    yield called
    assert called and called[0] == 0 and max(called) > 0


@pytest.mark.parametrize('method', METHODS)
def test_disconnected_and_memory(method, device_search):
    d = cp.asarray(np.r_[.9, 1., 1., 1.4, np.linspace(2., 5., 150), 6., 6.])

    def sigma(v):
        image = d*v
        image[-2:] += 5.9*v[-2:][::-1]
        return image

    adc = SimpleNamespace(tol_residual=1.e-9)
    ctl = rw.Rootwise(method=method, max_space=16)
    e, q, conv, res = rw.solve(adc, sigma, d, 5, None, ctl, cp)
    assert all(isinstance(x, cp.ndarray) for x in (e, q, conv, res))
    assert device_search == [0, 1, 2, 3, 4]
    assert_allclose(e.get(), [.1, .9, 1., 1., 1.4], atol=1.e-10, rtol=0.)
    assert_allclose((q @ q.T).get(), np.eye(5), atol=1.e-10, rtol=0.)
    assert adc.rootwise_info['restarts'] and adc.rootwise_info['peak_space'] == 16
    with pytest.raises(MemoryError, match='rootwise workspace'):
        rw.solve(adc, sigma, d, 5, None, rw.Rootwise(method=method, max_memory=.001), cp)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical'])
@pytest.mark.parametrize('fit', [False, True])
def test_determinants(method, mode, fit, device_search):
    if mode == 'radical':
        mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = ((0, 6), (0, 1))
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        frozen = (0, 3)
    row = determinant.check(mf, 4, frozen, fit=fit, triplet=mode == 'triplet',
                            solver=rw.Rootwise(method=method), gpu=True)
    assert row['energy'] < 1.e-9 and row['transition'] < 1.e-8


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('triplet', [True, False])
def test_selected_core(method, triplet, device_search):
    mf = radc_triplet.reference()
    core = (1, 3)
    fit = method == 'davidson'
    opts = dict(frozen=(0, 6), correlate_core=triplet, include_double_core=not triplet)
    if triplet:
        ref = radc_triplet_cvs.exact(mf, core, fit=fit, **opts)
        strength = ref.f
    else:
        ref = radc_cvs.independent(mf, 'ee', core, nroots=2,
                                   eri=adc_df.ao_fit(mf.mol) if fit else None, **opts)
        strength = ref.strength
    a = adc_ee.solve(mf, 2, solver=rw.Rootwise(method=method), core_orbitals=core,
                     triplet=triplet, gpu=True, auxbasis=adc_df.RI if fit else None, **opts)
    assert a.rank_check['counts']['backend'] == 'gpu'
    assert_allclose(a.E, ref.energy[:2], atol=1.e-10, rtol=0.)
    assert_allclose(a.P, strength[:2], atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('method', METHODS)
def test_restarted_group(method, device_search):
    mf = radc_triplet.reference('lih')
    a = adc_ee.solve(mf, 2, solver=rw.Rootwise(method=method, max_space=12), gpu=True)
    assert a.window_sizes == (2, 3) and len(a.E) == 3
    assert all(h['restarts'] and h['backend'] == 'gpu' for h in a.rootwise_history)
    assert_array_equal(a.rank_check['observed'][-1], [1, 3])
    assert_allclose(a.E[1], a.E[2], atol=1.e-10, rtol=0.)
