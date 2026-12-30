"""Compare independently rebuilt double-hybrid derivatives on CPU and GPU."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.dh_td_grad import AUXBASIS, ATOMS, CASES, solve
from electrolites import _cisd_ri, dh_td_grad as grad, triplet_grad
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case', ['global', 'triplet', 'frozen', 'core', 'mask',
                                  'lc', 'lc-mask', 'nori', 'nori-gp', 'nori-mask'])
def test_gpu_grad(case, monkeypatch):
    model, mode, root, window, projection, doubles = CASES[case]
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    args = (mol, model, mode == 'tda', root[0] == 's')
    cpu = solve(*args, window=window)
    gpu = solve(*args, window=window, gpu=True, solver='iterative')
    opts = dict(model=model, state=int(root[1:]), auxbasis=AUXBASIS,
                projection=projection, doubles=doubles, decompose=True)
    expected = grad.analyze(cpu, **opts)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU fallback')

    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    monkeypatch.setattr(triplet_grad, '_cpu_integrals', forbid)
    monkeypatch.setattr(_cisd_ri, '_cpu_gradient', forbid)
    result = grad.analyze(gpu, block_size=1, **opts)
    assert result['backend'] == 'gpu'
    assert max(result['root_residual'], result['response_residual'],
               result['orbital_residual'], result['rotation_residual']) < 1.e-8
    for name in ('density', 'difference', 'ground_density'):
        assert isinstance(result[name], cp.ndarray)
    for name in ('energy', 'gradient', 'ground_gradient', 'density', 'difference', 'ground_density',
                 'grid', 'ground_grid', 'ri_gradient', 'ground_ri_gradient', 'components',
                 'mp2_components', 'dipole', 'ground_dipole', 'shift_derivative'):
        np.testing.assert_allclose(host(result[name]), expected[name], rtol=0., atol=1.e-7)
    for key, part in result['parts'].items():
        assert isinstance(part['density'], cp.ndarray)
        for name, value in part.items():
            np.testing.assert_allclose(host(value), expected['parts'][key][name], rtol=0., atol=1.e-7)
