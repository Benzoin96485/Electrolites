"""Device projection and orbital relaxation on independent GPU references."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.td_window_grad import ATOMS, solve
from electrolites import cis_d, td_window_grad as grad, triplet_grad
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('window,method,singlet,tda,regime,point', [
    ('frozen', 'hf', True, True, 'vac', False),
    ('core', 'hf', False, False, 'vac', False),
    ('virtual', 'cam', True, False, 'vac', False),
    ('both', 'pbe0', False, True, 'vac', False),
    ('mask', 'pbe0', True, False, 'opt', False),
    ('mask', 'hf', False, False, 'eq', False),
    ('mask', 'hf', True, True, 'opt', True),
    ('mask', 'pbe', True, False, 'vac', False),
    ('both', 'vwn', False, False, 'eq', False),
])
def test_gpu_gradient(window, method, singlet, tda, regime, point, monkeypatch):
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    options = dict(window=window, method=method, singlet=singlet, tda=tda,
                   regime=regime, level=0, point=point)
    cpu = solve(mol, **options)
    gpu = solve(mol, gpu=True, **options)
    ref = grad.analyze(cpu)
    if window == 'frozen':
        native = cis_d.solve_frozen(gpu._td, 1, solver='dense')
        np.testing.assert_allclose(grad.kernel(native), ref['gradient'], atol=2.e-8, rtol=0.)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected host derivative or conversion')

    monkeypatch.setattr(triplet_grad, '_cpu_integrals', forbid)
    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    iterative = grad.solve_window(gpu._td, occupied=gpu.occupied, virtual=gpu.virtual,
                                  pair_mask=gpu.pair_mask, solver='iterative')
    for roots in (gpu, iterative):
        got = grad.analyze(roots)
        assert got['backend'] == 'gpu' and got['tda'] == tda and got['spin'] == ref['spin']
        assert got['pair_count'] == ref['pair_count']
        assert max(got['root_residual'], got['orbital_residual']) < 1.e-8
        for key in ('density', 'difference'):
            assert isinstance(got[key], cp.ndarray)
        for key in ('energy', 'gradient', 'grid_gradient', 'density', 'difference',
                    'occupied_response_norm', 'virtual_response_norm'):
            np.testing.assert_allclose(host(got[key]), ref[key], rtol=0., atol=2.e-8)
        if regime != 'vac':
            assert got['cpcm']['equilibrium'] == (regime == 'eq')
            np.testing.assert_allclose(got['cpcm']['gradient'], ref['cpcm']['gradient'],
                                       rtol=0., atol=2.e-8)
