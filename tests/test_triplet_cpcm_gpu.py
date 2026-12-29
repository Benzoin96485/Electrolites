"""Full response on GPU4PySCF solvent objects and native CuPy amplitudes."""
from functools import partial

import numpy as np
import pytest
from pyscf import gto

from benchmarks.tda_cpcm import ATOMS
from benchmarks.triplet_cpcm import differences, same_vectors, solve
from electrolites import tda_hessian, triplet_grad
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('method,eq,tda', [
    ('hf', False, False), ('pbe0', True, False), ('hf', False, True),
])
def test_native_triplets(method, eq, tda, monkeypatch):
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    solver = partial(solve, method=method, equilibrium=eq, level=0, tda=tda, optical=2.18)
    cpu, gpu = solver(mol), solver(mol, gpu=True)
    a = triplet_grad.analyze(cpu)
    same = same_vectors(cpu, gpu)
    original, target = gpu._scf, gpu.with_solvent

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    for obj in (gpu, original, same, same._scf):
        monkeypatch.setattr(obj, 'to_cpu', forbidden)
    for td in (same, gpu):
        b = triplet_grad.analyze(td, block_size=512)
        assert b['backend'] == 'gpu' and isinstance(b['density'], cp.ndarray)
        assert b['tda'] == tda
        assert b['cpcm']['transition_eps'] == (80.151 if eq else 2.18)
        assert b['cpcm']['coupling'] == 0.
        for key in ('energy', 'gradient', 'grid_gradient', 'density'):
            np.testing.assert_allclose(host(b[key]), a[key], atol=2.e-8, rtol=0.)
        for key in ('potential_gradient', 'matrix_gradient', 'ground_gradient'):
            np.testing.assert_allclose(b['cpcm'][key], a['cpcm'][key], atol=2.e-8, rtol=0.)
    assert gpu._scf is original and gpu.with_solvent is target
    if not tda and method == 'hf':
        rows = differences(gpu, b, partial(solver, gpu=True))
        assert rows[0]['min_overlap'] > .999 and abs(rows[0]['error']) < 2.e-8
    if tda:
        np.testing.assert_allclose(tda_hessian.gradient(gpu), b['gradient'], atol=1.e-9)
    original.with_solvent.eps = 2.
    original.with_solvent.build()
    with pytest.raises(ValueError, match='stale static C-PCM'):
        triplet_grad.kernel(gpu)
    if tda:
        with pytest.raises(ValueError, match='stale static C-PCM'):
            tda_hessian.kernel(gpu)
