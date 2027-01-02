"""Native dense and iterative GPU roots with scalar-ECP nuclear derivatives."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import utd_population_window as native
from benchmarks.triplet_grad import _polish
from electrolites import td_window_grad as r, utd_window_grad as u
from test_td_window_ecp_grad import compact, selection, solve

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('spin,method,tda,triplet', [
    (0, 'pbe0', False, False), (0, 'tpss', True, True),
    (1, 'pbe', False, False), (1, 'pbe0', True, False),
    (0, 'teh2', True, False), (1, 'teh2p', False, False)])
def test_window_on_gpu(spin, method, tda, triplet, monkeypatch):
    from pyscf import scf
    driver = u if spin else r
    if method.startswith('teh2'):
        mol = native.molecule(method)
        opts = dict(orbwin=native.WINDOWS[method]['vlow'] if spin else (10, 12, 14, 20))

        def run(gpu):
            mf = scf.UHF(mol) if spin else scf.RHF(mol)
            if gpu:
                mf = mf.to_gpu()
            mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
            _polish(mf, tol=2.e-12)
            td = mf.TDA() if tda else mf.TDHF()
            return driver.solve_window(td.set(nstates=3, conv_tol=1.e-10), **opts)
    else:
        opts = selection(spin)

        def run(gpu):
            return solve(compact(spin), method, tda, triplet, gpu)

    cpu, gpu = [run(flag) for flag in (False, True)]

    def forbid(*args, **kwargs):
        pytest.fail('unexpected conversion to CPU')

    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    expected = driver.analyze(cpu)
    for roots in (gpu, driver.solve_window(gpu._td, solver='iterative', **opts)):
        row = driver.analyze(roots)
        assert row['backend'] == 'gpu' and isinstance(row['density'], cp.ndarray)
        assert max(row['canonical_residual'], row['orbital_residual'], row['root_residual']) < 1.e-8
        print(spin, method, abs(row['gradient']-expected['gradient']).max(),
              abs(row['density'].get()-expected['density']).max())
        assert_allclose(row['gradient'], expected['gradient'], atol=1.e-7, rtol=0.)
        assert_allclose(row['density'].get(), expected['density'], atol=1.e-7, rtol=0.)
        assert_allclose(row['energy'], expected['energy'], atol=1.e-8, rtol=0.)
