"""Device VCD with nontrivial equilibrium PCM matrix derivatives."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import vcd_pcm as bench
from electrolites import _vcd, vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['COSMO-direct', 'IEF-PCM-ri-j', 'SS(V)PE-ri-jk',
                                  'pbe', 'tpssh', 'cam'])
def test_response(name):
    cfg = dict(bench.CASES[name])
    moving = cfg.pop('moving', False)
    m = bench._molecule(cfg.pop('label'))
    cpu = bench.solve(m, **cfg)
    gpu = bench.solve(m, **cfg, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    pcm = gpu.with_solvent
    q = pcm._intermediates['q_sym'].copy()
    eq = pcm.equilibrium_solvation
    ref, h = _vcd.response(cpu, True, 1.e-10, 100, grid_response=moving)
    a, g = _vcd.response(gpu, True, 1.e-10, 100, grid_response=moving)
    b = vib.vcd_tensors(gpu, grid_response=moving)
    for x in (a, b):
        assert x['backend'] == 'gpu'
        for key in ('apt', 'aat'):
            assert_allclose(x[key], ref[key], atol=4.e-6, rtol=0.)
    assert_allclose(g, h, atol=5.e-6, rtol=0.)
    cp.testing.assert_array_equal(q, pcm._intermediates['q_sym'])
    assert eq == pcm.equilibrium_solvation
