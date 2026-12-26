"""Host/device comparisons for reduced STEOM and fixed-T neutral EOM."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import bt_eom, local_eom as le, local_steom as local
import test_local_eom_gpu

mf = test_local_eom_gpu.mf


@pytest.fixture(scope='module')
def pair(mf):
    from electrolites.dlpno.rhf import DLPNO

    c = mf.mo_coeff[:, 1:5]
    s = DLPNO(mf.to_gpu(), c_lmo=c @ le.boys(mf.mol, c), triples=None,
              auxbasis='def2-svp-ri', ORCA_COMPAT=True, T_CUT_PNO=1e-5,
              T_CUT_PAIRS=.01, E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9)
    s.kernel()
    return [le.back_transform(s, backend=b) for b in ('cpu', 'gpu')]


@pytest.mark.parametrize('bt', [False, True])
def test_steom(pair, bt):
    a, b = [local.prepare(ref, 3, active=(3, 2), bt=bt) for ref in pair]
    for x, y in ((a.ip, b.ip), (a.ea, b.ea)):
        assert (x.space.size == x.space.full_size) == bt
        assert_allclose(x.steps[0].energies, y.steps[0].energies, atol=2e-8, rtol=0)
        assert_allclose(x.steps[0].full_residual, y.steps[0].full_residual, atol=2e-8)
    for triplet in (True, False):
        for method in ('steom', 'ih-fsmr'):
            x, y = [m.solve(3, triplet=triplet, method=method) for m in (a, b)]
            print('bt', bt, method, 'triplet', triplet, 'error', abs(x.energies-y.energies).max())
            assert_allclose(x.energies, y.energies, atol=2e-8, rtol=0)
            assert_allclose(x.active_character, y.active_character, atol=2e-7)
            if not triplet and method == 'steom':
                assert_allclose(a.simple_strengths(x), b.simple_strengths(y), atol=2e-8)
                assert_allclose(a.properties(x).oscillator,
                                b.properties(y).oscillator, atol=2e-8)


@pytest.mark.parametrize('triplet', [False, True])
def test_ee(pair, triplet):
    props = False if triplet else 'fixed_t'
    a, b = [bt_eom.kernel(ref, 3, triplet=triplet, properties=props) for ref in pair]
    print('EE', triplet, 'energy', abs(a.energies-b.energies).max())
    assert_allclose(a.energies, b.energies, atol=2e-8, rtol=0)
    assert_allclose(a.singles_weight, b.singles_weight, atol=2e-8, rtol=0)
    if props:
        x, y = a.absorption, b.absorption
        print('EE', triplet, 'f', abs(x.f-y.f).max())
        assert x.singles_residual > 1e-5
        assert_allclose(x.singles_residual, y.singles_residual, atol=2e-8, rtol=0)
        phase = np.sign(np.einsum('ki,ki->k', a.right, b.right))
        assert_allclose(x.f, y.f, atol=2e-8, rtol=0)
        assert_allclose(x.lam, y.lam, atol=2e-8, rtol=0)
        for u, v in ((x.dm_0k, y.dm_0k), (x.dm_k0, y.dm_k0)):
            assert_allclose(u, v*phase[:, None, None], atol=2e-8, rtol=0)
