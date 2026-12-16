"""Native GPU RHF/RKS triplets, moving grids, and charge partitions."""
import numpy as np
import pytest

import electrolites
from benchmarks.triplet_grad import molecule, solve
from electrolites import excited_population, triplet_grad
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('xc,tda', [('rhf', False), ('lda,vwn', True), ('pbe', False),
                                    ('pbe0', True), ('wb97x', False), ('tpss', True)])
def test_triplet_gradients(xc, tda):
    electrolites.enable('triplet_grad')
    mol = molecule('water-rhf-tda')
    cpu = solve(mol, xc, tda, level=1)
    gpu = solve(mol, xc, tda, gpu=True, level=1)
    a = triplet_grad.analyze(cpu)
    b = triplet_grad.analyze(gpu, block_size=2048)
    assert b['backend'] == 'gpu' and isinstance(b['density'], cp.ndarray)
    assert b['orbital_residual'] < 1e-8 and b['root_residual'] < 1e-7
    assert abs(a['excitation']-b['excitation']) < 5e-8
    assert abs(b['gradient'].sum(axis=0)).max() < 1e-9
    for key in ('gradient', 'grid_gradient', 'density'):
        np.testing.assert_allclose(host(b[key]), a[key], rtol=0, atol=2e-7)


@pytest.mark.parametrize('singlet', [True, False])
def test_relaxed_populations(singlet):
    mol = molecule('water-pbe-rpa')
    results = []
    for gpu in (False, True):
        td = solve(mol, 'pbe', False, level=1, gpu=gpu, singlet=singlet)
        methods = ('mulliken', 'lowdin', 'hirshfeld')
        results.append(excited_population.analyze(td, level=1, methods=methods, relaxed=True))
    a, b = results
    assert b['backend'] == 'gpu' and b['density'] == 'relaxed'
    for m in methods:
        for key in ('charges', 'delta_charges', 'orbital_response_charges'):
            np.testing.assert_allclose(b[m][key], a[m][key], rtol=0, atol=2e-7)
