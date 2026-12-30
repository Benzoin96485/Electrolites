"""CVS-EE triplet CUDA route against determinants and host derivatives."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

cp = pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ee')

from benchmarks.adc_df import RI  # noqa: E402
from benchmarks.radc_triplet import reference, result  # noqa: E402
from benchmarks.radc_triplet_cvs import exact, mixed  # noqa: E402
from benchmarks.uadc_xas import errors  # noqa: E402
from electrolites import adc_ops, radc_triplet, uadc_grad, uadc_population  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def water():
    return reference()


@pytest.mark.parametrize('core,frozen,fit,both,correlate', [
    ((0,), (), False, False, False), ((0,), (1, 3), True, False, True),
    ((1,), (0, 6), True, True, False), ((1, 3), (0,), False, True, True)])
def test_device_projector_and_response(water, core, frozen, fit, both, correlate):
    opts = dict(frozen=frozen, correlate_core=correlate, include_double_core=both)
    ref = exact(water, core, fit=fit, **opts)
    host, dev = [radc_triplet.solve(water, len(ref.energy), core_orbitals=core, gpu=gpu,
                                     auxbasis=RI if fit else None, **opts)
                 for gpu in (False, True)]
    assert dev.triplet_dimension == len(ref.energy) and np.isposinf(dev.next_energy)
    assert isinstance(dev._adc_es.U, cp.ndarray)
    q = radc_triplet._space_for(dev, cp)
    assert isinstance(q.plus, cp.ndarray)
    assert max(dev.residual) < 1.e-10 and dev.conv.all()
    assert_allclose(dev.single_weights(), host.single_weights(), atol=1.e-8)
    delta = errors(ref, result(dev))
    assert max(delta.values()) < 1.e-8, delta
    assert_allclose(dev.P, 0., atol=1.e-22)
    assert_allclose(dev.X[0], -dev.X[1], atol=1.e-11)
    assert_allclose(dev.get_spin_square()[0], 2., atol=1.e-9, rtol=0.)
    for convention in ('solver', 'all-active'):
        a, b = (uadc_grad.kernel(s, reference=convention) for s in (host, dev))
        assert a.backend == 'cpu' and b.backend == 'gpu'
        for key in ('energy', 'gradient', 'relative_gradient', 'dm1', 'spin_dm1', 'dipole'):
            assert_allclose(getattr(a, key), getattr(b, key), atol=1.e-8, rtol=0.)
        if convention == 'solver':
            pop = uadc_population.solve(dev, relaxed=True)[0]
            assert isinstance(pop.excited, cp.ndarray)
            assert_allclose(cp.asnumpy(pop.excited), b.dm1, atol=1.e-10)


@pytest.mark.parametrize('frozen,core,fit,both', [((), (0,), False, False),
                                                 ((0, 6), (1,), True, True)])
def test_mixed_device_operators(water, frozen, core, fit, both):
    b, x, delta = mixed(water, core, frozen=frozen, fit=fit, both=both, gpu=True)
    assert max(delta.values()) < 1.e-8, delta
    assert b.core_orbitals == (core, core)
    assert x['backend'] == 'gpu' and x['multiplicity'] == 3
    assert_allclose(*x['spin_transition_density'], atol=1.e-10)
    assert_allclose(adc_ops.analyze(b)['f_length'], 0., atol=1.e-20)


def test_guard_and_group():
    mf = reference('lih')
    a = radc_triplet.solve(mf, 3, gpu=True, frozen=1)
    with pytest.warns(RuntimeWarning, match='degenerate'):
        b = adc_ops.core_states(a, (0,), 2)
    with pytest.raises(ValueError, match='increase nroots'):
        adc_ops.core_valence(a, b, 'all', group_degenerate=True)
    edge = b.next_energy
    b.kernel(3)
    assert_allclose(b.E[2], edge, atol=1.e-10)
    assert not b.truncated_multiplet
    assert len(adc_ops.core_valence(a, b, 'all', group_degenerate=True)['energy']) == 4
    p = uadc_population.solve(b, [1, 2], group_degenerate=True)[0]
    assert_allclose(*cp.asnumpy(p.difference), atol=1.e-10)


def test_iterative_device_solve():
    mf = reference('water', 'cc-pvdz')
    opts = dict(ncvs=1, auxbasis=RI, tol_residual=1.e-9, max_space=80, max_cycle=180)
    a = radc_triplet.solve(mf, 5, **opts)
    b = radc_triplet.solve(mf.to_gpu(), 4, gpu=True, **opts)
    assert b.triplet_dimension == 2147 and b.conv.all()
    assert_allclose(b.next_energy, a.E[4], atol=2.e-10, rtol=0.)
    assert_allclose(b.E, a.E[:4], atol=2.e-10, rtol=0.)
    assert_allclose(abs(a.U[:, :4].T @ b.U), np.eye(4), atol=2.e-7)
    assert_allclose(b.P, 0., atol=1.e-20)
