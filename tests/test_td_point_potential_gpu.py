"""Validate the point model with native GPU4PySCF or optional accelerators."""
import sys

import numpy as np
import pytest
from pyscf import scf

from benchmarks import triplet_cpcm as restricted, utd_cpcm as unrestricted
from electrolites import excited_population, td_cpcm, utd_cpcm
from electrolites import td_point_potential as point
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('system,method,tda,eq,state', [
    ('water', 'hf', False, False, 1), ('water', 'pbe0', True, True, 1),
    ('nh2', 'uhf', True, True, 1), ('nh2', 'pbe', False, False, 1),
])
def test_point_gradient_and_density(system, method, tda, eq, state):
    mol = unrestricted.molecule(system)
    args = dict(method=method, tda=tda, equilibrium=eq, point=True, level=0,
                order=11, optical=1.92)
    if mol.spin:
        solve, analyze = unrestricted.solve, utd_cpcm.analyze
        args['roots'] = 4 if method == 'pbe' else 3
    else:
        solve, analyze = restricted.solve, td_cpcm.analyze
        # At eps_opt=1.92 a GPU Davidson cutoff of 1e-22 can leave all
        # three HF roots unconverged. The point benchmark uses 1e-16.
        args.update(singlet=True, nstates=3)
    cpu = solve(mol, **args)
    gpu = solve(mol, **args, gpu=True, iterative=True)
    a, b = analyze(cpu, state), analyze(gpu, state)
    assert b['backend'] == 'gpu' and isinstance(b['density'], cp.ndarray)
    assert b['cpcm']['solute_potential'] == 'point'
    assert b['cpcm']['transition_eps'] == (80.151 if eq else 1.92)
    for key in ('energy', 'gradient', 'density'):
        np.testing.assert_allclose(host(b[key]), a[key], atol=1.e-7, rtol=0)
    for key in ('ground_gradient', 'difference_gradient', 'transition_gradient', 'coupling'):
        np.testing.assert_allclose(b['cpcm'][key], a['cpcm'][key], atol=1.e-7, rtol=0)
    np.testing.assert_allclose(point.scf_gradient(gpu._scf), point.scf_gradient(cpu._scf),
                               atol=1.e-7, rtol=0)
    p, q = [excited_population.densities(td, state, relaxed=True) for td in (gpu, cpu)]
    assert isinstance(p['relaxed'], cp.ndarray)
    np.testing.assert_allclose(host(p['relaxed']), q['relaxed'], atol=1.e-7, rtol=0)
    for obj in (gpu, gpu._scf, gpu.with_solvent, gpu._scf.with_solvent):
        for call in (obj.to_cpu, obj.to_gpu, obj.nuc_grad_method):
            with pytest.raises(NotImplementedError, match='point-potential'):
                call()
    with pytest.raises(NotImplementedError):
        gpu.reset()
    other = gpu.copy()
    other._scf.reset()
    assert other._scf.with_solvent.intopt is None
    with pytest.raises(ValueError, match='stale'):
        excited_population.densities(other)
    assert gpu._scf.converged and gpu._scf.with_solvent.intopt is not None
    gpu.with_solvent.eps = 1.99
    gpu.with_solvent.build()
    with pytest.raises(ValueError, match='recompute|static dielectric'):
        excited_population.densities(gpu)


def test_batched_point_response_and_native_pcm():
    from gpu4pyscf.solvent import pcm
    mol = unrestricted.molecule('water')
    bare = scf.RHF(mol)
    cpu = point.attach(bare, lebedev_order=11).with_solvent
    gpu = point.attach(bare.to_gpu(), lebedev_order=11).with_solvent
    gaussian = pcm.PCM(mol).set(eps=cpu.eps, lebedev_order=11, surface_discretization_method='ISWIG')
    for obj in (gpu, gaussian):
        obj.build()
    for key in ('switch_fun', 'charge_exp', 'grid_coords'):
        cp.testing.assert_array_equal(gaussian.surface[key], gpu.surface[key])
    rng = np.random.default_rng(413)
    dm = rng.normal(size=(8, mol.nao, mol.nao))
    proposal = dm+dm.transpose(0, 2, 1)
    d = cp.asarray(proposal)
    ref = cpu._B_dot_x(proposal)
    fast = sys.modules.get('electrolites.fastpcmbatch')
    if fast:
        start = fast.stats()['batched']
    out = gpu._B_dot_x(d)
    if fast and fast._PATCHED and fast.MIN_BATCH <= len(d):
        assert fast.stats()['batched'] >= start+2
    cp.testing.assert_allclose(out, cp.asarray(ref), atol=2.e-10, rtol=0)
    assert float(cp.max(abs(out-gaussian._B_dot_x(d)))) > 1.e-6
    cp.testing.assert_allclose(out, gpu._B_dot_x(d), atol=1.e-12, rtol=0)
