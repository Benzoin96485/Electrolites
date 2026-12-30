"""Independent CPU/GPU SCF and projected CIS(D) derivatives."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.cis_d_grad import AUXBASIS, SCALES
from benchmarks.td_window_grad import ATOMS, solve
from electrolites import _cisd_ri, cis_d, cis_d_grad as grad, triplet_grad
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('window,singlet,state,tag', [
    ((0, -1, -1, -1), True, 1, 'full'),
    ((0, -1, -1, -1), False, 2, 'scs'),
    ('frozen', True, 2, 'full'),
    ('core', False, 1, 'full'),
    ('virtual', True, 1, 'scs'),
    ('both', False, 1, 'full'),
    ('mask', True, 1, 'full'),
    ('mask', False, 2, 'scs'),
])
def test_ri_cis_d_gpu(window, singlet, state, tag, monkeypatch):
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    cpu = solve(mol, 'hf', singlet, True, window=window)
    gpu = solve(mol, 'hf', singlet, True, window=window, gpu=True, solver='iterative')
    opts = dict(state=state, auxbasis=AUXBASIS, scaling=SCALES[tag], decompose=window == 'mask')
    reference = grad.analyze(cpu, **opts)

    def forbid(*args, **kwargs):
        pytest.fail('CPU gradient or reference conversion in GPU derivative')

    monkeypatch.setattr(_cisd_ri, '_cpu_gradient', forbid)
    monkeypatch.setattr(triplet_grad, '_cpu_integrals', forbid)
    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    result = grad.analyze(gpu, block_size=1, **opts)
    assert result['backend'] == 'gpu' and result['singlet'] == singlet
    for name in ('density', 'difference', 'ground_density'):
        assert isinstance(result[name], cp.ndarray)
    for k in ('energy', 'excitation', 'components', 'mp2_components', 'density', 'difference',
              'ground_density', 'gradient', 'ground_gradient', 'excitation_gradient', 'ri_gradient',
              'ground_ri_gradient', 'dipole', 'ground_dipole', 'excitation_dipole', 'shift_derivative'):
        np.testing.assert_allclose(host(result[k]), reference[k], rtol=0., atol=2.e-8)
    assert max(result['rotation_residual'], result['orbital_residual'], result['cis_residual']) < 1.e-8
    if window == 'frozen':
        native = cis_d.solve_frozen(gpu._td, 1, solver='dense')
        np.testing.assert_allclose(grad.kernel(native, **opts), result['gradient'], atol=2.e-8, rtol=0.)
    if window == 'mask':
        for label, part in result['parts'].items():
            assert isinstance(part['density'], cp.ndarray)
            for k, value in part.items():
                np.testing.assert_allclose(host(value), reference['parts'][label][k], rtol=0., atol=2.e-8)
        np.testing.assert_allclose(grad.dipole(gpu, **opts), result['dipole'], atol=2.e-8, rtol=0.)
