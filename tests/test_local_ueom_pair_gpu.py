"""Projected A100 spin actions vs CPU panels and explicit UCCSD controls."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_ueom as le, local_ueom_pair as pair
import test_local_eom_gpu
from test_local_ueom import AUX, NH2, _mf

# Reuse the module-scoped pytest fixtures.
mf = test_local_eom_gpu.mf


@pytest.fixture(scope='module')
def solver(mf):
    from electrolites.dlpno.uhf import UDLPNO
    from electrolites.dlpno.reference_cpu import CPUUDLPNO
    source = _mf(NH2, '6-31g')
    options = dict(reference='qro', auxbasis=AUX, triples=None, E_CONVERGENCE=1e-10,
                   R_CONVERGENCE=1e-9, T_CUT_PAIRS=.004, T_CUT_PNO=1e-4)
    # Anchor the LMO rotation before classifying strong pairs. Independent
    # localization can change the pair energies by several millihartree.
    host = CPUUDLPNO(source, ensure_minimum=True, **options)
    host.stop_after = 'mp2'
    host.kernel()
    d = UDLPNO(source.to_gpu(), c_lmo=host.orb.C_lmo, **options)
    d.kernel()
    assert_allclose(d.e['lmp2'], host.e['lmp2'], atol=1e-9, rtol=0.)
    assert {p for p, strong in zip(d.pl.pairs, d.strong) if strong} == {
        p for p, strong in zip(host.pl.pairs, host.strong) if strong}
    return d


@pytest.fixture(scope='module', params=('zero', 'mp2'))
def refs(solver, request):
    ref = pair.from_dlpno(solver, missing=request.param)
    bt = le.back_transform(solver, missing=request.param)
    assert not ref.strong.all() and np.tril(ref.strong, -1).any()
    assert ref.cc.t2 is None and ref.cc._scf._eri is None
    assert_allclose(ref.e_reference, bt.e_reference, atol=1e-9, rtol=0.)
    return ref, bt


@pytest.mark.parametrize('sector', ('IP', 'EA'))
@pytest.mark.parametrize('spin', ('alpha', 'beta'))
def test_device_pair_actions(refs, sector, spin):
    ref, bt = refs
    control = le.Problem(bt, sector)
    host = pair.Problem(ref, sector, tile=9)
    gpu = pair.Problem(ref, sector, mode='projected', backend='gpu', tile=7)
    for space in (ref.local_space(spin, sector=sector), ref.full_space(spin, sector=sector)):
        x = np.random.default_rng(58).normal(size=(3, space.size))
        assert_allclose(host.diagonal(space), gpu.diagonal(space), atol=1e-11, rtol=0.)
        gpu.release_intermediates()
        for left in (False, True):
            a = host.action(space, x, left=left)
            b = gpu.action(space, x, left=left)
            c = control.action(space, x, left=left)
            print(ref.missing, sector, spin, space.size, left,
                  'direct', abs(a-b).max(), 'canonical', abs(b-c).max())
            assert_allclose(a, b, atol=1e-10, rtol=0.)
            assert_allclose(b, c, atol=1e-8, rtol=0.)
        assert gpu._h is None
        roots = gpu.solve_local(space, 2, method='davidson', check_full=True)
        answer = control.solve(space, 2, method='dense')
        print('roots', abs(roots.energies-answer.energies).max(),
              'residual', abs(roots.full_residual-answer.full_residual).max())
        assert_allclose(roots.energies, answer.energies, atol=1e-8, rtol=0.)
        assert_allclose(roots.full_residual, answer.full_residual, atol=1e-8, rtol=0.)
