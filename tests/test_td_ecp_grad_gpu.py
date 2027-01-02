"""Independent native SCF, amplitudes and adjoints on GPU for scalar ECPs."""
import numpy as np
import pytest

from benchmarks import td_ecp_grad as b, utd_cpcm
from electrolites import td_ecp_grad as grad
from test_excited_population_ecp import compact

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name', ['rbh-tda', 'teh2-triplet-rpa', 'teh2p-rpa',
                                  'hgh2-triplet-tda', 'pbe0', 'tpss'])
def test_device(name, monkeypatch):
    if '-' in name:
        cpu, gpu = [b.solve(name, gpu=device) for device in (False, True)]
    else:
        cpu, gpu = [utd_cpcm.solve(compact(1), method=name, tda=name == 'tpss',
                                   eps=None, gpu=device) for device in (False, True)]
    expected = grad.analyze(cpu)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    monkeypatch.setattr(gpu, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    result = grad.analyze(gpu)
    assert result['backend'] == 'gpu'
    assert isinstance(result['density'], cp.ndarray)
    assert max(result['root_residual'], result['orbital_residual'],
               result['canonical_residual']) < 1.e-8
    print(name, abs(result['gradient']-expected['gradient']).max(),
          abs(result['energy']-expected['energy']))
    for key in ('gradient', 'grid_gradient', 'energy', 'excitation'):
        np.testing.assert_allclose(result[key], expected[key], atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(result['density'].get(), expected['density'], atol=1.e-7, rtol=0.)
