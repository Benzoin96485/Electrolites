"""LR-C-PCM derivatives on native GPU4PySCF references."""
from functools import partial

import numpy as np
import pytest
from pyscf import gto

from benchmarks.tda_cpcm import ATOMS
from benchmarks.td_cpcm import PARTITIONS
from benchmarks.triplet_cpcm import differences, same_vectors, solve
from electrolites import excited_population, td_cpcm, tda_hessian, triplet_grad
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('method,eq,singlet,tda', [
    ('hf', False, True, False), ('pbe0', True, True, False),
    ('cam', False, True, False), ('hf', True, True, True), ('hf', False, False, False),
])
def test_device_response(method, eq, singlet, tda, monkeypatch):
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    solver = partial(solve, method=method, singlet=singlet, tda=tda,
                     equilibrium=eq, level=0, optical=2.18)
    cpu, gpu = solver(mol), solver(mol, gpu=True)
    ref = td_cpcm.analyze(cpu)
    same = same_vectors(cpu, gpu)

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    for obj in (gpu, gpu._scf, same, same._scf):
        monkeypatch.setattr(obj, 'to_cpu', forbidden)
    monkeypatch.setattr(triplet_grad, '_cpu_integrals', forbidden)
    for td in (same, gpu):
        r = td_cpcm.analyze(td)
        assert r['backend'] == 'gpu' and r['tda'] == tda
        assert r['spin'] == ('singlet' if singlet else 'triplet')
        assert r['cpcm']['transition_eps'] == (80.151 if eq else 2.18)
        for key in ('energy', 'gradient', 'density', 'difference', 'grid_gradient'):
            np.testing.assert_allclose(host(r[key]), ref[key], atol=2.e-8, rtol=0.)
        for key in ('gradient', 'ground_gradient', 'difference_gradient', 'transition_gradient',
                    'matrix_gradient', 'potential_gradient', 'coupling'):
            np.testing.assert_allclose(r['cpcm'][key], ref['cpcm'][key], atol=2.e-8, rtol=0.)
    dm = excited_population.densities(gpu, relaxed=True)
    for key in ('relaxed', 'orbital_response', 'transition'):
        assert isinstance(dm[key], cp.ndarray)
    np.testing.assert_allclose(host(dm['relaxed'].sum(axis=0)), ref['density'], rtol=0., atol=2.e-8)
    a, b = [excited_population.analyze(t, methods=PARTITIONS, level=2, relaxed=True)
            for t in (cpu, gpu)]
    for part in PARTITIONS:
        for key in ('charges', 'delta_charges', 'orbital_response_charges'):
            np.testing.assert_allclose(a[part][key], b[part][key], atol=2.e-8, rtol=0.)
    if tda:
        np.testing.assert_allclose(tda_hessian.gradient(gpu), ref['gradient'], rtol=0., atol=2.e-8)
    elif not singlet:
        np.testing.assert_allclose(triplet_grad.kernel(gpu), ref['gradient'], rtol=0., atol=2.e-8)
    elif method == 'hf':
        checks = differences(gpu, r, partial(solver, gpu=True))
        assert checks[0]['min_overlap'] > .999 and abs(checks[0]['error']) < 2.e-8
    gpu._scf.with_solvent.eps = 2.
    gpu._scf.with_solvent.build()
    with pytest.raises(ValueError, match='stale static'):
        excited_population.densities(gpu, relaxed=True)
