"""Unrestricted projected first derivatives with native GPU response and contractions."""
import numpy as np
import pytest

from benchmarks import utd_cpcm as b
from benchmarks.td_pair_mask import selection
from electrolites import cis_d, utd_window_grad as u

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('method,tda,regime', [
    ('uhf', True, 'frozen'), ('uhf', False, 'inactive'), ('pbe0', False, 'vac'),
    ('tpss', True, 'vac'), ('pbe', False, 'opt'), ('uhf', True, 'point'), ('uhf', False, 'eq')])
def test_projected_gpu(method, tda, regime, monkeypatch):
    opts = selection(1)
    if regime == 'inactive':
        opts['pair_mask'][1][:] = False
    if regime == 'frozen':
        opts = dict(orbwin=((1, -1, -1, -1),)*2)
    mol = b.molecule(basis='6-31g')
    params = dict(tda=tda, roots=3, eps=80. if regime in ('eq', 'opt', 'point') else None,
                  equilibrium=regime == 'eq', point=regime == 'point', window=opts)
    td, gpu = [b.solve(mol, method, gpu=flag, **params) for flag in (False, True)]
    expected = u.analyze(td)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    trials = [gpu, u.solve_window(gpu._td, solver='iterative', **opts)]
    if regime == 'frozen':
        trials.append(cis_d.solve_frozen(gpu._td, 1, solver='dense'))
    for roots in trials:
        g = u.analyze(roots)
        assert g['backend'] == 'gpu' and g['pairs_by_spin'] == expected['pairs_by_spin']
        assert max(g['root_residual'], g['orbital_residual'], g['canonical_residual']) < 1.e-8
        print(method, tda, regime, abs(g['gradient']-expected['gradient']).max())
        for key in ('gradient', 'grid_gradient', 'energy', 'complement_residual'):
            np.testing.assert_allclose(g[key], expected[key], atol=1.e-7, rtol=0.)
        for key in ('difference', 'density', 'orbital_response'):
            assert isinstance(g[key], cp.ndarray)
            np.testing.assert_allclose(g[key].get(), expected[key], atol=1.e-7, rtol=0.)
