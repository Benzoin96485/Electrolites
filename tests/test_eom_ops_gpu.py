"""Paired optical operators with native GPU4PySCF and fitted EOM roots."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import eom_ops as bench
from electrolites import eom_ops


@pytest.mark.parametrize('charge', [2, 1, 0])
def test_gpu_ee(charge):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    mf = bench.reference(charge, restricted=charge != 1)
    mc, p = bench.solve(mf, gpu=True)
    kwargs = dict(semiclassical=True, angular_points=50)
    s = eom_ops.analyze(mc, p, gpu=True, **kwargs)
    host = eom_ops.analyze(mc, p, gpu=False, **kwargs)
    assert s['backend'] == 'gpu' and host['backend'] == 'cpu'
    for key, value in s.items():
        if isinstance(value, np.ndarray):
            assert_allclose(value, host[key], atol=1.e-9, rtol=1.e-10, err_msg=key)
    assert_allclose(s['f_length'], p['f'], atol=1.e-10)
    assert_allclose(s['dipole_0k'], p['mu_0k'], atol=2.e-10)
    assert_allclose(s['dipole_k0'], p['mu_k0'], atol=2.e-10)
    if charge == 2:
        energy, dm = bench.exact(mf)
        target = eom_ops.from_ao(mf.mol, energy, dm, dm.transpose(0, 2, 1), **kwargs)
        for field in ('energy', 'R_length', 'R_velocity', 'R_semiclassical', 'df_semiclassical',
                      'f_length', 'f_velocity', 'f_second_length', 'f_second_velocity', 'f_semiclassical'):
            assert_allclose(s[field], target[field], atol=1.e-8, rtol=0., err_msg=field)
    if charge == 1:
        from test_eom_ops import _determinants
        g, h = _determinants(mc, p)
        for values, key in ((g, 'dm_0k'), (h, 'dm_k0')):
            for block, target in zip(p[key], values):
                assert_allclose(block, target, atol=2.e-10)


def test_gpu_low_frequency():
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    from test_eom_ops import model
    mc, p, _ = model(True)
    gpu, cpu = [eom_ops.analyze(mc, p, gpu=g, semiclassical=True) for g in (True, False)]
    assert_allclose(gpu['df_semiclassical'], cpu['df_semiclassical'], atol=2.e-12)
    assert_allclose(gpu['R_semiclassical'], cpu['R_semiclassical'], atol=2.e-10)
