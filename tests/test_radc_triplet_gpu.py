"""Triplet EE-ADC(2) GPU projection and properties against host and spin operators."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

cp = pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ee')

from benchmarks import radc_triplet as bench  # noqa: E402
from benchmarks.adc_df import RI, ao_fit  # noqa: E402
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
    return bench.reference()


@pytest.mark.parametrize('frozen', [None, 1, [0, 3], [1, 5]])
@pytest.mark.parametrize('aux', [None, RI])
def test_dense_and_derivatives(water, frozen, aux):
    nroots = 3
    ref = bench.independent(water, frozen or 0, nroots=nroots,
                            eri=ao_fit(water.mol) if aux else None,
                            state_pairs=[(0, 1)])
    host, dev = [radc_triplet.solve(water, nroots, gpu=gpu, frozen=frozen, auxbasis=aux)
                 for gpu in (False, True)]
    assert isinstance(dev._adc_es.U, cp.ndarray)
    assert host.spin_channels == dev.spin_channels == ('triplet',)*nroots
    assert dev.conv.all() and max(dev.residual) < 1.e-11
    assert_allclose(host.next_energy, dev.next_energy, atol=1.e-10, rtol=0.)
    actual = bench.result(dev)
    for key, value in errors(ref, actual).items():
        assert value < 2.e-9, (key, value)
    assert_allclose(dev.P, 0., atol=1.e-22)
    assert_allclose(dev.X[0], -dev.X[1], atol=2.e-11)
    assert_allclose(dev.get_spin_square()[0], 2., atol=1.e-9, rtol=0.)
    sign = np.sign(np.einsum('snpq,snpq->n', ref.transition, actual.transition))
    pair = adc_ops.transition_density(dev, 0, 1, spin_resolved=True)
    assert_allclose(pair*sign[0]*sign[1], ref.state_pairs[:, 0], atol=2.e-9, rtol=0.)
    state = uadc_population.solve(dev)[0]
    assert_allclose(cp.asnumpy(state.nto().singular_values), 0., atol=1.e-11)
    assert state.nto(spin_resolved=True).singular_values.max() > .4
    dh, dd = (uadc_grad.kernel(a) for a in (host, dev))
    assert dd.backend == 'gpu'
    for key in ('energy', 'gradient', 'relative_gradient', 'dm1', 'dipole', 'spin_dm1'):
        assert_allclose(getattr(dh, key), getattr(dd, key), atol=2.e-8, rtol=0.)
    relaxed = uadc_population.solve(dev, relaxed=True)[0]
    assert_allclose(dd.dm1, cp.asnumpy(relaxed.excited), atol=1.e-10)


def test_single_and_split_multiplet():
    a = radc_triplet.solve(bench.reference('hydrogen'), gpu=True)
    assert np.isposinf(a.next_energy)
    assert_allclose(a.P, 0., atol=1.e-22)
    mf = bench.reference('ammonia')
    with pytest.warns(RuntimeWarning, match='degenerate'):
        partial = radc_triplet.solve(mf, 2, gpu=True, frozen=1)
    assert partial.truncated_multiplet
    with pytest.raises(ValueError, match='complete|increase nroots'):
        uadc_grad.kernel(partial, 1)
    guard = partial.next_energy
    partial.kernel(3)
    assert not partial.truncated_multiplet and partial.next_energy > guard
    assert_allclose(partial.E[2], guard, atol=2.e-12, rtol=0.)
    p = uadc_population.solve(partial, [1, 2], group_degenerate=True)[0]
    assert_allclose(*cp.asnumpy(p.difference), atol=1.e-10)


@pytest.mark.parametrize('aux', [None, RI])
def test_davidson(aux):
    mf = bench.reference('water', '6-31g')
    opts = dict(frozen=1, auxbasis=aux, tol_residual=1.e-9)
    host = radc_triplet.solve(mf, 5, **opts)
    dev = radc_triplet.solve(mf.to_gpu(), 4, gpu=True, **opts)
    assert dev.triplet_dimension > 512 and dev.conv.all()
    assert_allclose(dev.next_energy, host.E[4], atol=1.e-9, rtol=0.)
    assert_allclose(dev.E, host.E[:4], atol=1.e-9, rtol=0.)
    assert_allclose(abs(host.U[:, :4].T @ dev.U), np.eye(4), atol=2.e-7)
    assert_allclose(adc_ops.transient(dev)['f_length'],
                    adc_ops.transient(radc_triplet.solve(mf, 4, **opts))['f_length'],
                    atol=2.e-8, rtol=0.)
