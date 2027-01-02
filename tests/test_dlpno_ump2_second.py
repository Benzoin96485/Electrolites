"""Local UHF pair response, including spin labels and moving subspaces."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import dlpno_ump2_second as bench
from electrolites.dlpno_ump2 import DLPNO_UMP2


@pytest.mark.parametrize('fit, frozen, scaled', [(None, True, False), ('J', True, True),
                                                ('JK', False, False)])
def test_canonical(fit, frozen, scaled):
    assert max(bench.canonical(fit=fit, frozen=frozen, scaled=scaled)) < 1.e-8


@pytest.mark.parametrize('case', ['fixed', 'core', 'distant'])
def test_components(case):
    kw = dict(fit='JK', frozen=False, scaled=True) if case == 'core' else {}
    if case == 'distant':
        kw = dict(atom=bench.DIMER)
    mp = bench.solve(**kw)
    assert any(q[1] < 0 for row in mp.links for q in row)
    z, err, adjoint = bench.check(mp, step=.0008 if case == 'distant' else .0005)
    assert err[:, 0].max() < 5.e-9
    assert err[:-1, 1].max() < 8.e-8
    assert err[-1, 1] < 3.e-6
    assert adjoint < 5.e-7
    assert z.diagnostics[0]['pno_motion']['rate'] > 0.
    for spin in ('aa', 'bb', 'ab'):
        assert abs(z.components[spin+'.pno_trunc'][0, 0]) > 1.e-6
        if case == 'distant':
            assert abs(z.components[spin+'.dipole'][0, 0]) > 1.e-6


def test_spin_fields():
    mp = bench.solve()
    v = np.einsum('x,xij->ij', bench.PROBE, mp.mol.intor('int1e_r', comp=3))
    s = mp.s
    zero = np.zeros_like(v)
    probes = np.array([[v, zero], [zero, v], [s, zero]])
    z = mp.field_hessian(probes)
    expected = np.einsum('xsij,sij->x', probes, mp.make_rdm1())
    assert_allclose(z.gradient, expected, atol=1.e-8, rtol=0.)
    assert_allclose(z.total[:, 2], 0., atol=1.e-8, rtol=0.)
    a = mp.analytic_polarizability()
    mp.mf.max_memory = 0.
    with pytest.raises(MemoryError, match='three-centre'):
        mp.field_hessian(v)
    assert_allclose(z.total.sum(), -bench.PROBE @ a @ bench.PROBE, atol=1.e-8, rtol=0.)
    for k in z.components:
        assert_allclose(z.components[k][:, 2], 0., atol=1.e-8, rtol=0.)


def test_no_pairs_and_guards():
    mp = bench.solve(atom='H 0 0 0', frozen=False)
    z = mp.field_hessian()
    assert_allclose(z.total, z.components['reference'])
    ref = bench.solve(atom='H 0 0 0', fit='J', frozen=False)
    assert_allclose(z.total, ref.field_hessian().total, atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError, match='symmetric'):
        mp.field_hessian([[[1.]]])
    with pytest.raises(ValueError, match='finite'):
        mp.field_hessian(mp.s+1j)
    with pytest.raises(ValueError, match='backend'):
        mp.field_hessian(backend='cuda')
    with pytest.raises(ValueError, match='tolerance'):
        mp.field_hessian(energy_tolerance=-1.)
    with pytest.raises(NotImplementedError, match='UHF'):
        DLPNO_UMP2(mp.mf.to_uks().run()).field_hessian()


@pytest.mark.parametrize('case', ['distant', 'device'])
def test_gpu(case):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.is_available():
            pytest.skip('device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('device required')
    mp = bench.solve(atom=bench.DIMER) if case == 'distant' else bench.solve(
        backend='gpu', scaled=True)
    v = np.einsum('x,xij->ij', bench.PROBE, mp.mol.intor('int1e_r', comp=3))
    a = mp.field_hessian(v, backend='numpy')
    b = mp.field_hessian(v, backend=None if case == 'device' else 'cupy')
    mp.gpu_memory = 1.e-5
    with pytest.raises(MemoryError, match='dense three-centre'):
        mp.field_hessian(v, backend='cupy')
    for k in a.components:
        assert_allclose(a.gradients[k], b.gradients[k], rtol=0., atol=1.e-9)
        assert_allclose(a.components[k], b.components[k], rtol=0., atol=1.e-8)
