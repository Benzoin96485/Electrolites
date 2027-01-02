"""Closed-shell two-electron response on the same CPU and GPU orbital reference."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import multipole as mp
from test_paired_mgga import pair

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('xc,method,ae', [
    ('tpss', 'exact', False), ('tpssh', 'j', False), ('tpssh', 'jk', False),
    ('r2scan', 'exact', False), ('tpss', 'exact', True)])
def test_device(xc, method, ae, monkeypatch):
    from electrolites import fastdfj, polar_gpu  # noqa: F401

    cpu = pair(xc, method, small=True, ae=ae)
    gpu = cpu.to_gpu()
    monkeypatch.setattr(gpu, 'to_cpu', lambda: pytest.fail('CPU fallback'))
    for tau in ('canonical', 'dobson'):
        opts = dict(velocity=True, tau=tau, ecp_velocity=None if ae else 'nonlocal')
        a = mp.polarizability(cpu, .12j, **opts)
        b = mp.polarizability(gpu, .12j, **opts)
        assert b['backend'] == 'gpu' and b['residual'] < 1.e-8
        for key in a:
            if isinstance(a[key], np.ndarray):
                assert_allclose(a[key], b[key], atol=2.e-7, rtol=1.e-8, err_msg=key)
        assert_allclose(polar_gpu.polarizability(gpu, .12j, tau=tau), a['dipole_dipole'],
                        atol=2.e-7, rtol=1.e-8)
    c = mp.hyperpolarizability(cpu)
    d = polar_gpu.hyperpolarizability(gpu)
    print(xc, method, ae, abs(c-d).max())
    assert_allclose(c, d, atol=3.e-6, rtol=1.e-7)
