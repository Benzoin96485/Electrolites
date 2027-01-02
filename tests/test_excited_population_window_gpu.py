"""Device roots, canonical rotations and atomic partitions in restricted windows."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks import excited_population_ecp as ecp, td_window_grad as b
from benchmarks.triplet_grad import _polish
from electrolites import cis_d, excited_population as ep

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def build(case, gpu):
    if case.startswith('teh2'):
        mf = scf.RHF(ecp.molecule(case))
        if gpu:
            mf = mf.to_gpu()
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
        assert mf.converged
        _polish(mf, tol=1.e-12)
        td = mf.TDA() if case.endswith('tda') else mf.TDHF()
        td.set(nstates=3, conv_tol=1.e-9, lindep=1.e-18)
        return ep.solve_window(td, orbwin=(10, 11, 13, 17))
    window, method, singlet, approx, regime = case.split('-')
    mol = gto.M(atom=b.ATOMS['water'], basis='6-31g', verbose=0)
    return b.solve(mol, method, singlet == 's', approx == 'tda', regime, level=0,
                   window=window, point=regime == 'opt', gpu=gpu)


@pytest.mark.parametrize('case', ['frozen-hf-s-tda-vac', 'core-hf-t-td-vac',
                                  'mask-pbe0-t-tda-vac', 'mask-hf-s-td-opt',
                                  'both-pbe0-s-tda-eq', 'teh2-tda', 'teh2-rpa'])
def test_projected_gpu(case, monkeypatch):
    cpu, gpu = build(case, False), build(case, True)
    opts = dict(methods=('mulliken', 'lowdin', 'hirshfeld'), level=2, relaxed=True)
    a = ep.analyze(cpu, **opts)
    ref = ep.densities(cpu, relaxed=True)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    iterative = ep.solve_window(gpu._td, occupied=gpu.occupied, virtual=gpu.virtual,
                                pair_mask=gpu.pair_mask, solver='iterative')
    largest = 0.
    for roots in (gpu, iterative):
        d = ep.densities(roots, relaxed=True)
        assert d['backend'] == 'gpu'
        assert max(d['root_residual'], d['orbital_residual'],
                   d['window']['canonical_residual']) < 1.e-8
        assert d['window']['pair_count'] == a['window']['pair_count']
        phase = np.sign(np.sum(ref['transition']*d['transition'].get()))
        assert phase != 0.
        p = ep.analyze(roots, **opts)
        for key, value in ref.items():
            if isinstance(value, np.ndarray):
                assert isinstance(d[key], cp.ndarray)
                x = d[key].get()
                if key == 'transition':
                    x *= phase
                largest = max(largest, float(abs(x-value).max()))
        for method in opts['methods']:
            for key, value in a[method].items():
                if isinstance(value, np.ndarray):
                    x = p[method][key]
                    if key.startswith('transition'):
                        x = phase*x
                    largest = max(largest, float(abs(x-value).max()))
    print(case, largest)
    assert largest < 1.e-7
    if case.startswith('frozen'):
        native = cis_d.solve_frozen(gpu._td, 1, solver='dense')
        d = ep.densities(native, relaxed=True)
        np.testing.assert_allclose(d['relaxed'].get(), ref['relaxed'], rtol=0., atol=1.e-8)
