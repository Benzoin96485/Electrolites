"""A100 gradient regressions on fixed and independently converged orbitals."""
import numpy as np
import pytest

from electrolites import stda_grad
from test_stda_grad import _mf


@pytest.fixture(scope='module')
def cp():
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    return cp


@pytest.mark.parametrize('spin,xc', [(0, None), (1, None), (0, 'pbe0'), (1, 'pbe0')])
def test_fixed_scf(cp, spin, xc):
    mf = _mf(spin, xc)
    gpu = mf.to_gpu()
    for tda, singlet, et in [(True, True, np.inf), (False, True, 14.)]+(
            [] if spin else [(False, False, 14.)]):
        opts = dict(tda=tda, singlet=singlet, ethresh=et, pthresh=5.e-4, block_size=4)
        a, b = [stda_grad.analyze(ref, **opts) for ref in (mf, gpu)]
        assert a['backend'] == 'cpu' and b['backend'] == 'gpu'
        if np.isfinite(et):
            assert b['nweak'] and abs(b['pt_shift']).max() > 1.e-8
        for key in ('configurations', 'primary'):
            np.testing.assert_array_equal(a[key], b[key])
        for key in ('density', 'difference'):
            assert isinstance(b[key], cp.ndarray)
            np.testing.assert_allclose(b[key].get(), a[key], atol=1.e-8, rtol=0)
        for key in ('gradient', 'ground_gradient', 'excitation_gradient', 'gamma_gradient', 'pt_shift'):
            np.testing.assert_allclose(b[key], a[key], atol=2.e-8, rtol=0)


@pytest.mark.parametrize('spin,xc', [(0, 'pbe0'), (1, None)])
def test_device_scf(cp, spin, xc):
    opts = dict(tda=False, ethresh=14., mo_window=45., pthresh=5.e-4)
    a, b = [stda_grad.analyze(_mf(spin, xc, gpu=gpu), **opts) for gpu in (False, True)]
    assert b['backend'] == 'gpu'
    np.testing.assert_array_equal(a['configurations'], b['configurations'])
    np.testing.assert_allclose(b['gradient'], a['gradient'], atol=2.e-7, rtol=0)
