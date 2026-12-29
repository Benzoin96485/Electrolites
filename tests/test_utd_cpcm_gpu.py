"""Native spin-density and first-derivative calculations on a CUDA device."""
from functools import partial

import numpy as np
import pytest

from benchmarks.utd_cpcm import PARTITIONS, differences, molecule, same_vectors, solve
from electrolites import excited_population, utd_cpcm
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('system,method,tda,eq,state', [
    ('nh2', 'uhf', False, False, 1), ('ch2', 'pbe0', True, True, 2),
    ('nh2', 'pbe', False, True, 1), ('nh2', 'cam', False, False, 1),
    ('nh2', 'tpss', True, False, 1),
])
def test_native_unrestricted(system, method, tda, eq, state, monkeypatch):
    mol = molecule(system)
    # At these thresholds the equilibrium PBE Casida solver leaves the
    # third of three roots unconverged. Four requested roots converge.
    solver = partial(solve, method=method, tda=tda, equilibrium=eq, optical=2.18,
                     roots=4 if method == 'pbe' else 3)
    cpu, gpu = solver(mol), solver(mol, gpu=True, iterative=method in ('pbe', 'uhf'))
    same = same_vectors(cpu, gpu)
    ref = utd_cpcm.analyze(cpu, state)

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected transfer to CPU')

    for obj in (gpu, gpu._scf, same, same._scf):
        monkeypatch.setattr(obj, 'to_cpu', forbidden)
    monkeypatch.setattr(utd_cpcm, '_cpu_integrals', forbidden)
    for td in (same, gpu):
        r = utd_cpcm.analyze(td, state)
        assert r['backend'] == 'gpu' and r['tda'] == tda
        assert r['cpcm']['transition_eps'] == (80.151 if eq else 2.18)
        for key in ('density', 'difference', 'orbital_response'):
            assert isinstance(r[key], cp.ndarray)
        for key in ('density', 'difference', 'gradient', 'grid_gradient', 'energy'):
            np.testing.assert_allclose(host(r[key]), ref[key], atol=1.e-7, rtol=0.)
        for key in ('ground_gradient', 'difference_gradient', 'transition_gradient', 'coupling'):
            np.testing.assert_allclose(r['cpcm'][key], ref['cpcm'][key], atol=1.e-7, rtol=0.)
    d = excited_population.densities(gpu, state, relaxed=True)
    np.testing.assert_allclose(host(d['relaxed']), ref['density'], atol=1.e-7, rtol=0.)
    a, b = [excited_population.analyze(t, state, methods=PARTITIONS, level=2, relaxed=True)
            for t in (cpu, gpu)]
    for part in PARTITIONS:
        for key in ('charges', 'spin', 'delta_spin', 'orbital_response_spin'):
            np.testing.assert_allclose(a[part][key], b[part][key], atol=1.e-7, rtol=0.)
    if method == 'uhf':
        rows = differences(gpu, state, partial(solver, gpu=True), b, host(d['relaxed']),
                           gradient=r['gradient'], fd='direction')
        assert len(rows) == 3
        assert max(abs(row['error']) for row in rows) < 2.e-8
    gpu._scf.with_solvent.eps = 2.
    gpu._scf.with_solvent.build()
    with pytest.raises(ValueError, match='stale static'):
        excited_population.densities(gpu, state, relaxed=True)
