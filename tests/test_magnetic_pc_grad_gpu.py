"""GPU decoupling, DF conversion and native one-electron magnetic response."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import magnetic_pc_grad as demo
from electrolites.efg_hfc import hfc_grad
from electrolites.scalar_rel import scalar_relativistic, scaled_zora

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('no GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def check(cpu, gpu, axes, atol=5e-8):
    assert cpu.with_x2c.xp is np and gpu.with_x2c.xp is cp
    assert gpu.with_x2c.mol is gpu.mol
    assert cpu.with_x2c.mol is cpu.mol
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    host = hfc_grad(cpu, directions=axes)
    device = hfc_grad(gpu, directions=axes)
    for a, b in zip(host, device):
        assert a['backend'] == 'cpu' and b['backend'] == 'gpu'
        assert a['picture_change'] == b['picture_change']
        assert b['response_residual'] < 1.e-9
        for key in ('dA', 'dA_dip', 'dA_antisym', 'dA_iso', 'drho_spin'):
            scale = 1. if key == 'drho_spin' else a['prefactor']
            assert_allclose(a[key]/scale, b[key]/scale, rtol=0, atol=atol)


@pytest.mark.parametrize('case', ['dkh22_gauss', 'x2c2'])
def test_one_electron(case):
    from gpu4pyscf import scf as gscf

    ref = demo.model(case)
    settings = ref.with_x2c.settings()
    check(ref, ref.to_gpu(), None)
    # Native GPU4PySCF HF1e returns a single occupied spin orbital.
    gpu = scalar_relativistic(gscf.HF(ref.mol), **settings)
    gpu.chkfile = None
    gpu.kernel()
    assert gpu.converged
    check(ref, gpu, demo.AXIS)
    assert gpu.mo_coeff.ndim == 2


@pytest.mark.parametrize('method, xc, df, finite', [
    ('dkh2', 'HF', True, False), ('x2c', 'PBE0', True, False),
    ('dkh2', 'PBE0', False, True), ('zora', 'HF', True, False)])
def test_device_conversion(method, xc, df, finite):
    # In a density-fitted calculation the outer converter may copy attributes
    # after the scalar wrapper has already been converted. Keep both sources
    # valid, retain the reference settings and never share the helper.
    cpu = demo.nh2(method, xc, 0., finite=finite, speed=17., df=df)
    helper, cache = cpu.with_x2c, cpu.with_x2c._cache
    gpu = cpu.to_gpu()
    axes = np.stack((demo.nh.DIRECTION, -.3*demo.nh.DIRECTION))
    assert helper is cpu.with_x2c and helper._cache is cache
    assert helper is not gpu.with_x2c
    assert gpu.converged and cpu.converged
    assert helper.settings() == gpu.with_x2c.settings()
    check(cpu, gpu, axes)
    if df:
        old = gpu.with_x2c._cache
        restored = gpu.to_cpu()
        assert restored.with_x2c not in (helper, gpu.with_x2c)
        assert gpu.with_x2c._cache is old
        check(restored, gpu, axes)
    if method == 'zora':
        assert isinstance(scaled_zora(gpu)['mo_energy'], cp.ndarray)
        cpu.with_x2c.potential = 'nuclear'
        with pytest.raises(ValueError, match='settings|converge'):
            hfc_grad(cpu.to_gpu(), directions=axes)


@pytest.mark.parametrize('method', ['dkh2', 'x2c'])
def test_native_radical(method):
    opts = dict(speed=17., finite=True)
    cpu = demo.nh2(method, 'HF', 0., **opts)
    gpu = demo.nh2(method, 'HF', 0., device=True, **opts)
    assert_allclose(gpu.e_tot, cpu.e_tot, atol=1e-9, rtol=0)
    check(cpu, gpu, demo.nh.DIRECTION, atol=1e-7)
