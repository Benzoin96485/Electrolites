"""Native device point-potential controls for scalar probes and total energies."""
from numpy.testing import assert_allclose
import pytest

from benchmarks import scalar_point_potential as demo
from electrolites import scalar_point_potential as point

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case', demo.CASES)
def test_native(case):
    options = demo.options(case)
    host = demo.model.solve(0., **options)
    gpu = demo.model.solve(0., gpu=True, **options)
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    assert isinstance(gpu.with_solvent.v_grids_n, cp.ndarray)
    assert gpu.with_x2c.xp is cp
    assert_allclose(host.e_tot, gpu.e_tot, atol=1.e-8, rtol=0)
    assert_allclose(point.scf_gradient(host), point.scf_gradient(gpu), atol=1.e-8, rtol=0)
    for call in (gpu.to_cpu, gpu.to_gpu, gpu.TDA, gpu.nuc_grad_method):
        with pytest.raises(NotImplementedError):
            call()
    gs = gpu.copy()
    before = gs.with_solvent._intermediates
    v = before['q'].copy()
    axes = None if case in ('nh2-x2c', 'h2o-dkh1') else demo.model.ref.DIRECTION
    a, b = [demo.model.response(x, directions=axes) for x in (host, gs)]
    assert gs.with_solvent._intermediates is before
    cp.testing.assert_array_equal(before['q'], v)
    for x, y in zip(a, b, strict=True):
        assert x['solvent'] == y['solvent'] and y['solvent']['solute_potential'] == 'point'
        assert y['backend'] == 'gpu' and y['response_residual'] < 1.e-8
        for key in ('dV', 'drho0', 'dA', 'dA_antisym', 'drho_spin'):
            if key in x:
                p = x['prefactor'] if key.startswith('dA') else 1.
                assert_allclose(x[key]/p, y[key]/p, atol=5.e-8, rtol=0)
    gs.reset()
    assert gpu.converged and not gs.converged
    gpu._check_solved()
