"""Device derivatives, recomputed roots and an independent GPU RI-UMP2."""
import numpy as np
import pytest

from benchmarks import ucis_d_grad as bench
from electrolites import _cisd_ri, cis_d, ucis_d_grad as grad, utd_cpcm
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
    name, window, state, tag = case.split('-')
    mol = bench.molecule(name, '6-31g')
    cpu = bench.solve(mol, window)
    gpu = bench.solve(mol, window, gpu=True, solver='iterative')
    opts = dict(state=int(state), auxbasis=bench.AUXBASIS, scaling=bench.SCALING[tag],
                decompose=True, block_size=2)
    expected = grad.analyze(cpu, **opts)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU fallback')

    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    monkeypatch.setattr(_cisd_ri, '_cpu_gradient', forbid)
    monkeypatch.setattr(utd_cpcm, '_cpu_integrals', forbid)
    actual = grad.analyze(gpu, **opts)
    assert actual['backend'] == 'gpu'
    assert isinstance(actual['density'], cp.ndarray)
    for k in ('energy', 'components', 'mp2_components', 'ri_gradient', 'gradient', 'dipole',
              'density', 'ground_gradient', 'ground_density', 'ground_dipole', 's2'):
        np.testing.assert_allclose(host(actual[k]), expected[k], atol=3.e-8, rtol=0.)
    for part in expected['parts']:
        for k in ('gradient', 'dipole', 'density'):
            np.testing.assert_allclose(host(actual['parts'][part][k]), expected['parts'][part][k],
                                       atol=3.e-8, rtol=0.)


@pytest.mark.parametrize('name,frozen,tag', [('nh2', 0, 'full'), ('ch2', 1, 'scs')])
def test_gpu_mp2(name, frozen, tag):
    from gpu4pyscf.mp.dfump2 import DFUMP2
    from electrolites import dfmp2_grad
    mol = bench.molecule(name, 'def2-svp')
    td = bench.solve(mol, 'frozen' if frozen else 'full', gpu=True)
    scale = bench.SCALING[tag]
    out = grad.analyze(td, 1, auxbasis=bench.AUXBASIS, scaling=scale)
    if frozen:
        other = cis_d.solve_frozen(td._scf.TDA().set(nstates=3), frozen, solver='dense')
        g = grad.kernel(other, 1, auxbasis=bench.AUXBASIS, scaling=scale)
        np.testing.assert_allclose(out['gradient'], g, atol=1.e-9, rtol=0.)
    mp = DFUMP2(td._scf, auxbasis=bench.AUXBASIS, frozen=frozen or None)
    mp.pt, mp.ps = scale[:2]
    mp.kernel()
    g = dfmp2_grad.Gradients(mp)
    g.z_tol = 1.e-10
    expected = g.kernel()
    d = dfmp2_grad.make_rdm1_relaxed(mp, ao_repr=True, z_tol=1.e-10)
    np.testing.assert_allclose(out['ground_gradient'], host(expected), atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(host(out['ground_density']), host(d), atol=1.e-8, rtol=0.)
