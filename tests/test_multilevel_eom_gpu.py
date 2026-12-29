"""Check the public GPU DLPNO driver and reduced IP/EA actions together."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from electrolites import multilevel_eom as ml
import test_local_eom_gpu
from test_multilevel_eom import AUX, MIX, _solver, _source, _spins

# Reuse the module-scoped pytest fixtures.
mf = test_local_eom_gpu.mf


@pytest.fixture(params=[0, 1], scope='module')
def models(mf, request):
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    source, groups = _source(request.param)
    d = DLPNO_CCSD_T(source, triples=None, auxbasis=AUX, fragments=groups,
                     pair_levels=MIX, E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9)
    d.kernel()
    host = _solver(source, groups, MIX, c_lmo=d.solver.orb.C_lmo)
    a, b = ml.from_dlpno(host), ml.from_dlpno(d)
    assert_array_equal(a.lmo_fragments, b.lmo_fragments)
    assert_allclose(a.reference.e_reference, b.reference.e_reference, atol=1e-8, rtol=0.)
    return host, d


@pytest.fixture(params=[False, True], scope='module')
def pair(models, request):
    exclusions = [(0, 0)] if request.param else []
    return tuple(ml.from_dlpno(obj, hf_pairs=exclusions) for obj in models)


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_multilevel_device(pair, sector):
    a, b = pair
    cpu, gpu = a.problem(sector), b.problem(sector, backend='gpu', tile=5)
    same_ground = b.problem(sector)
    assert gpu.backend == 'gpu'
    cuts = {(1, 0): 1e-5} if sector == 'IP' else {1: 1e-5}
    for spin in _spins(a):
        x = a.local_space(sector, spin=spin, cutoffs=cuts)
        y = b.local_space(sector, spin=spin, cutoffs=cuts)
        assert_array_equal(a.dimensions(x), b.dimensions(y))
        vectors = np.random.default_rng(809).normal(size=(3, x.full_size))
        frame_error = abs(x.expand(x.compress(vectors))-y.expand(y.compress(vectors))).max()
        print(sector, spin, 'ground projector difference', frame_error)
        assert frame_error < 2e-6
        for left in (True, False):
            p = x.expand(cpu.action(x, x.compress(vectors), left=left))
            q = y.expand(gpu.action(y, y.compress(vectors), left=left))
            r = y.expand(same_ground.action(y, y.compress(vectors), left=left))
            common = y.expand(cpu.action(y, y.compress(vectors), left=left))
            print(sector, spin, left, 'independent', abs(p-q).max(), 'fixed', abs(r-q).max())
            # Distinguish the ground PNO drift from the action at fixed
            # PNOs, then isolate the device error with T held fixed too.
            assert_allclose(p, q, atol=5e-6, rtol=0.)
            assert_allclose(common, q, atol=2e-7, rtol=0.)
            assert_allclose(r, q, atol=1e-10, rtol=0.)
        host = cpu.solve_local(x, 2, method='dense', check_full=True)
        device = gpu.solve_local(y, 2, method='dense', check_full=True)
        print('roots', abs(host.energies-device.energies).max(),
              'full', abs(host.full_residual-device.full_residual).max(),
              'character', abs(a.character(host)-b.character(device)).max())
        assert_allclose(host.energies, device.energies, atol=2e-8, rtol=0.)
        assert_allclose(host.full_residual, device.full_residual, atol=2e-8, rtol=0.)
        assert_allclose(a.character(host), b.character(device), atol=1e-7, rtol=0.)
        report = b.residuals(gpu, device)
        assert_allclose(report.full, device.full_residual, atol=2e-12, rtol=0.)
        updated = b.enlarge(gpu, device, add=1)
        assert not b.dimensions(updated)[b.hf].any()
