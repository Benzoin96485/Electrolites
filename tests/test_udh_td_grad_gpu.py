"""Spin-resolved UKS derivatives on fresh GPU references."""
import numpy as np
import pytest

from benchmarks import udh_td_grad as bench
from electrolites import _cisd_ri, dh_td, dh_td_grad, udh_td_grad as grad, utd_cpcm
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case', bench.CASES)
def test_gpu_grad(case, monkeypatch):
    name, model, mode, state, window, projection, doubles = bench.options(case)
    mol = bench.molecule(name, '6-31g')
    cpu = bench.solve(mol, model, mode == 'tda', window=window)
    gpu = bench.solve(mol, model, mode == 'tda', window=window, gpu=True, solver='iterative')
    opts = dict(model=model, state=state, projection=projection, doubles=doubles,
                auxbasis=bench.AUXBASIS, decompose=True)
    expected = grad.analyze(cpu, **opts)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU fallback')

    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    monkeypatch.setattr(_cisd_ri, '_cpu_gradient', forbid)
    monkeypatch.setattr(utd_cpcm, '_cpu_integrals', forbid)
    result = dh_td_grad.analyze(gpu, block_size=1, **opts)
    assert result['backend'] == 'gpu' and result['reference'] == 'UKS'
    assert max(result['orbital_residual'], result['root_residual'],
               result['rotation_residual'], result['response_residual']) < 1.e-8
    for k in ('density', 'ground_density', 'difference'):
        assert isinstance(result[k], cp.ndarray)
    for k in ('energy', 'density', 'ground_density', 'difference', 'gradient', 'ground_gradient',
              'dipole', 'ground_dipole', 'ri_gradient', 'ground_ri_gradient', 'grid', 'ground_grid',
              'mp2_components', 'components', 'shift_derivative', 'reference_s2'):
        np.testing.assert_allclose(host(result[k]), expected[k], atol=1.e-7, rtol=0.)
    for label, part in result['parts'].items():
        assert isinstance(part['density'], cp.ndarray)
        for k, value in part.items():
            np.testing.assert_allclose(host(value), expected['parts'][label][k], atol=1.e-7, rtol=0.)


@pytest.mark.parametrize('case', ['global', 'scaled', 'frozen', 'nori'])
def test_gpu_ump2(case):
    """The independent DF-UMP2 gradient holds the KS grid fixed."""
    from gpu4pyscf.mp.dfump2 import DFUMP2
    from gpu4pyscf.tdscf.uks import TDDFT
    from electrolites import dfmp2_grad
    name, model, mode, state, window, projection, doubles = bench.options(case)
    td = bench.solve(bench.molecule(name, '6-31g'), model, mode == 'tda', gpu=True, window=window)
    opts = dict(model=model, state=state, projection=projection, doubles=doubles,
                auxbasis=bench.AUXBASIS, grid_response=False)
    r = grad.analyze(td, **opts)
    frozen = 1 if window == 'frozen' else None
    if frozen:
        other = dh_td.solve_frozen(TDDFT(td._scf).set(nstates=3), 1, solver='dense')
        np.testing.assert_allclose(grad.kernel(other, **opts), r['gradient'], atol=1.e-9, rtol=0.)
    mp = DFUMP2(td._scf, auxbasis=bench.AUXBASIS, frozen=frozen)
    mp.pt, mp.ps = r['ground_scaling']
    mp.kernel()
    g = dfmp2_grad.Gradients(mp)
    g.z_tol = 1.e-10
    expected = g.kernel()
    dm = dfmp2_grad.make_rdm1_relaxed(mp, ao_repr=True, z_tol=1.e-10)
    np.testing.assert_allclose(r['ground_gradient'], host(expected), atol=3.e-8, rtol=0.)
    np.testing.assert_allclose(host(r['ground_density']), host(dm), atol=3.e-8, rtol=0.)
