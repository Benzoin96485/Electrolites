"""Spin-selective roots and relaxed AO densities solved directly on A100."""
import numpy as np
import pytest

from benchmarks import excited_population_ecp as ecp, utd_cpcm as b
from benchmarks.td_pair_mask import selection
from benchmarks.utd_population_window import WINDOWS
from electrolites import cis_d, excited_population as ep

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('tag,method,tda,regime', [
    ('frozen', 'uhf', False, 'vac'), ('mask', 'uhf', True, 'vac'),
    ('mask', 'pbe0', False, 'vac'), ('mask', 'pbe', False, 'opt'),
    ('mask', 'uhf', True, 'point'), ('mask', 'uhf', False, 'eq'),
    ('teh2p', 'uhf', True, 'vac'), ('teh2p', 'uhf', False, 'vac')])
def test_spin_window_device(tag, method, tda, regime, monkeypatch):
    if tag == 'teh2p':
        mol = ecp.molecule(tag)
        window = dict(orbwin=WINDOWS[tag]['both'])
    else:
        mol = b.molecule(basis='6-31g')
        window = selection(1) if tag == 'mask' else dict(orbwin=((1, -1, -1, -1),)*2)
    options = dict(method=method, tda=tda, roots=3, eps=None if regime == 'vac' else 80.,
                   equilibrium=regime == 'eq', point=regime == 'point', window=window)
    cpu, gpu = [b.solve(mol, gpu=device, **options) for device in (False, True)]
    opts = dict(methods=b.PARTITIONS, relaxed=True, level=2)
    density, expected = ep.densities(cpu, relaxed=True), ep.analyze(cpu, **opts)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    monkeypatch.setattr(gpu._scf, 'to_cpu', forbid)
    monkeypatch.setattr(gpu._td, 'to_cpu', forbid)
    iterative = ep.solve_window(gpu._td, **window, solver='iterative')
    largest = 0.
    for roots in (gpu, iterative):
        d = ep.densities(roots, relaxed=True)
        assert d['backend'] == 'gpu'
        assert max(d['root_residual'], d['orbital_residual'],
                   d['window']['canonical_residual']) < 1.e-8
        assert d['window']['pairs_by_spin'] == expected['window']['pairs_by_spin']
        phase = np.sign(np.sum(density['transition']*d['transition'].get()))
        assert phase != 0.
        for key, value in density.items():
            if isinstance(value, np.ndarray):
                assert isinstance(d[key], cp.ndarray)
                x = d[key].get()
                if key == 'transition':
                    x *= phase
                largest = max(largest, float(abs(x-value).max()))
        p = ep.analyze(roots, **opts)
        for partition in b.PARTITIONS:
            for key, value in expected[partition].items():
                if isinstance(value, np.ndarray):
                    x = p[partition][key]
                    if key.startswith('transition'):
                        x = x*phase
                    largest = max(largest, float(abs(x-value).max()))
    print(tag, method, tda, regime, largest)
    assert largest < 1.e-7
    if tag == 'frozen':
        native = cis_d.solve_frozen(gpu._td, 1, solver='dense')
        d = ep.densities(native, relaxed=True)
        np.testing.assert_allclose(d['relaxed'].get(), density['relaxed'], atol=1.e-8, rtol=0.)
