"""Device derivatives including actual AO evaluation and the orbital solve."""
import numpy as np
import pytest

from benchmarks import ct_mcpdft_gradient as bench
from electrolites import _ct_grid, ct_mcpdft_grad, dcdcas_grad

cp = pytest.importorskip('cupy')
if not cp.cuda.is_available():
    pytest.skip('CUDA device required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case, state, model', [
    ('sa', 1, 'lda'), ('unequal', 0, 'pbe'), ('nh2', 0, 'ex'),
    ('water', 1, 'sf'), ('triplet', 0, 'pbe0'), ('ion', 0, 'pbe'),
])
def test_gpu_response(case, state, model, monkeypatch):
    mc = bench.reference(**bench.CASES[case])
    opts = dict(bench.MODELS[model], state=state, grids=bench.mesh(mc.mol, 1, build=True))
    cpu = ct_mcpdft_grad.response(mc, **opts)
    g = cpu.gradient()
    calls = dict(grid=0, hessian=0, transform=0)
    block = _ct_grid.Grid._block
    hessian = dcdcas_grad._Stationary.hessian
    transform = dcdcas_grad._transform

    def check_block(self, atom, ao, w, dw):
        assert all(isinstance(x, cp.ndarray) for x in (ao, w, dw, self.factor))
        assert ao.shape[0] == (4 if model == 'lda' else 10)
        calls['grid'] += 1
        return block(self, atom, ao, w, dw)

    def check_hessian(self):
        result = hessian(self)
        assert isinstance(result, cp.ndarray)
        calls['hessian'] += 1
        return result

    def check_transform(c, eri):
        assert isinstance(c, cp.ndarray) and isinstance(eri, cp.ndarray)
        calls['transform'] += 1
        return transform(c, eri)

    monkeypatch.setattr(_ct_grid.Grid, '_block', check_block)
    monkeypatch.setattr(dcdcas_grad._Stationary, 'hessian', check_hessian)
    monkeypatch.setattr(dcdcas_grad, '_transform', check_transform)
    r = ct_mcpdft_grad.response(mc, **opts, device='gpu', block_size=1500)
    err = np.max(abs(r.gradient() - g))
    print(case, state, model, err, calls)
    assert calls['grid'] > mc.mol.natm and calls['hessian'] == calls['transform'] == 1
    assert abs(r.e_tot - cpu.e_tot) < 1.e-10 and err < 1.e-9
    for key in ('one', 'two', 'overlap', 'grid_basis', 'grid_motion', 'grid_weight'):
        ar = getattr(r, key)
        assert isinstance(ar, cp.ndarray)
        assert abs(ar.get() - getattr(cpu, key)).max() < 1.e-9
    assert abs(r.dipole() - cpu.dipole()).max() < 1.e-9
