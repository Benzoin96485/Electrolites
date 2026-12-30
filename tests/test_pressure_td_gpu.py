"""CPU and A100 agree with the same ground, transition and reaction fields."""
import numpy as np
import pytest

from benchmarks.pressure_td import solve
from electrolites import pressure_td

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name,options', [
    ('water_rhf_pv', {}),
    ('water_pv_only', dict(full=True, solvent='eq')),
    ('water_cpcm', dict(full=True)),
    ('water_pbe', dict(solvent='opt', full=True)),
    ('water_pbe', dict(xc='tpssh', triplet=True, surface='DROP')),
    ('nh2_uhf', dict(solvent='opt', surface='SWIG')),
    ('nh2_pbe0', dict(full=True, solvent='eq')),
    ('nh2_pbe0', dict(full=True, xc='tpss', surface='SWIG')),
])
def test_pressure_states(name, options, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('unexpected SCF or TD backend conversion')

    a = solve(name, **options)
    b = solve(name, gpu=True, **options)
    for obj in (b._bare._scf, b._bare, b._original):
        monkeypatch.setattr(obj, 'to_cpu', forbidden, raising=False)
    assert isinstance(b.e, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(b.e), a.e, atol=2.e-8, rtol=0.)
    np.testing.assert_allclose(b.oscillator_strength(), a.oscillator_strength(), atol=2.e-8, rtol=0.)
    for i in (1, 2):
        ref, test = pressure_td.analyze(a, i), pressure_td.analyze(b, i)
        assert test['backend'] == 'gpu' and test['device'] == b.e.device.id
        assert 'surface_moments' in test['host_terms']
        for key in ('density', 'difference'):
            assert isinstance(test[key], cp.ndarray)
            np.testing.assert_allclose(cp.asnumpy(test[key]), ref[key], rtol=0., atol=2.e-8)
        for key in ('dipole', 'gradient', 'grid_gradient'):
            np.testing.assert_allclose(test[key], ref[key], rtol=0., atol=1.e-8)
        for key in ('d_pv', 'd_gostshyp', 'd_ground', 'd_difference', 'd_transition', 'coupling'):
            np.testing.assert_allclose(test['pressure'][key], ref['pressure'][key], rtol=0., atol=1.e-10)
        if 'cpcm' in ref:
            for key in ('d_ground', 'd_difference', 'd_transition', 'coupling'):
                np.testing.assert_allclose(test['cpcm'][key], ref['cpcm'][key], rtol=0., atol=1.e-9)
