"""Device projected actions on the same pair reference as CPU direct panels."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_eom as le, local_eom_pair as pair
import test_local_eom_gpu

# Reuse the module-scoped pytest fixtures.
mf = test_local_eom_gpu.mf


@pytest.fixture(scope='module')
def solver(mf):
    from electrolites.dlpno.rhf import DLPNO
    c = mf.mo_coeff[:, 1:5]
    s = DLPNO(mf.to_gpu(), c_lmo=c @ le.boys(mf.mol, c), triples=None,
              auxbasis='def2-svp-ri', ORCA_COMPAT=True, T_CUT_PNO=1e-5,
              T_CUT_PAIRS=.01, E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9)
    s.kernel()
    return s


@pytest.mark.parametrize('sector', ['IP', 'EA'])
@pytest.mark.parametrize('missing', ['mp2', 'zero'])
def test_gpu_pair_reference(solver, sector, missing):
    ref = pair.from_dlpno(solver, missing=missing)
    assert ref.cc.t2 is None and not ref.strong.all()
    bt = le.back_transform(solver, missing=missing)
    assert_allclose(ref.e_reference, bt.e_reference, atol=1e-11, rtol=0.)
    explicit = le.Problem(bt, sector)
    host = pair.Problem(ref, sector, tile=5)
    device = pair.Problem(ref, sector, mode='projected', backend='gpu', tile=11)
    for space in (ref.local_space(sector), ref.full_space(sector)):
        z = np.random.default_rng(31).normal(size=(2, space.size))
        assert_allclose(host.diagonal(space), device.diagonal(space), atol=1e-11, rtol=0.)
        device.release_intermediates()
        for left in (True, False):
            x = host.action(space, z, left=left)
            y = device.action(space, z, left=left)
            c = explicit.action(space, z, left=left)
            print(sector, missing, space.size, left, 'direct', abs(x-y).max(),
                  'canonical', abs(y-c).max())
            assert_allclose(x, y, atol=1e-10, rtol=0.)
            assert_allclose(y, c, atol=1e-10, rtol=0.)
        assert device._h is None
        roots = device.solve_local(space, 2, method='davidson', check_full=True)
        for left, vectors in ((False, roots.right), (True, roots.left)):
            residual = explicit.action(space, vectors, left=left)-roots.energies[:, None]*vectors
            assert np.max(np.linalg.norm(residual, axis=1)/np.linalg.norm(vectors, axis=1)) < 1e-8
        target = explicit.solve(space, 2, method='davidson')
        print('roots', abs(target.energies-roots.energies).max(),
              'residual', abs(target.full_residual-roots.full_residual).max())
        assert_allclose(roots.energies, target.energies, atol=1e-8, rtol=0.)
        assert_allclose(roots.full_residual, target.full_residual, atol=1e-8, rtol=0.)
