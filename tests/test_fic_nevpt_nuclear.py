"""Order-resolved nuclear derivatives of orbital-relaxed FIC-NEVPT."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import mcscf

from benchmarks.fic_nevpt_nuclear import CASES, check
from benchmarks.fic_nevpt_relax import canonical, optimized
from electrolites.fic_nevpt import fic_nevpt


@pytest.mark.parametrize('case', CASES)
def test_displaced_energies(case):
    report = check(*case)
    print(report)
    assert report['min_overlap'] > .999
    assert report['errors'][-1] < 5e-9
    assert report['errors'][1] < .35*report['errors'][0] + 1e-9
    assert report['translation'] < 1e-9
    assert report['torque'] < 1e-9
    if case[4] == 'casscf':
        assert report['reference_error'] < 1e-9


def test_full_cas_no_external_space():
    mc = canonical('H 0 0 0; H 0 0 .74')
    full = mcscf.CASSCF(mc._scf, 2, 2).run()
    expected = full.nuc_grad_method().kernel()
    assert abs(expected[0, 2]) > .001
    for ref, state in [('rhf', mc), ('casscf', full)]:
        r = fic_nevpt(state, 4)
        assert r.dimension == 0
        p = r.properties().relaxed(ref, mc=state)
        grad = p.nuclear_gradient(by_order=True)
        assert grad.shape == (5, 2, 3)
        assert_allclose(grad[0], expected, atol=1e-11, rtol=0)
        assert_allclose(grad[1:], 0., atol=1e-12, rtol=0)
        assert_allclose(p.nuclear_gradient(), expected, atol=1e-11, rtol=0)


def test_gradient_requires_orbital_and_metric_response():
    mc = canonical()
    p = fic_nevpt(mc, 3, nfrozen=1).properties()
    with pytest.raises(ValueError, match='orbital response'):
        p.relaxed().nuclear_gradient()
    with pytest.raises(MemoryError, match='max_memory'):
        p.relaxed('rhf', mc=mc, max_memory=.001).nuclear_gradient()
    with pytest.raises(ValueError, match='gap|near-degenerate'):
        p.relaxed('rhf', mc=mc, gap_tol=1.).nuclear_gradient()
    with pytest.raises(ValueError, match='cutoff|metric'):
        p.relaxed('rhf', mc=mc, metric_tol=1.).nuclear_gradient()
    mc._scf.converged = False
    with pytest.raises(ValueError, match='converged'):
        p.relaxed('rhf', mc=mc).nuclear_gradient()


def test_reference_must_remain_physical_even_with_cached_density():
    mc = canonical()
    p = fic_nevpt(mc, 3, nfrozen=1).properties().relaxed('rhf', mc=mc)
    p.make_rdm1()
    mc.get_hcore = lambda *args: mc._scf.get_hcore() + np.eye(mc.mol.nao) * .001
    with pytest.raises(ArithmeticError, match='field-free'):
        p.nuclear_gradient()
    mc.mol.set_geom_(mc.mol.atom_coords() + .5, unit='Bohr')
    with pytest.raises(ValueError, match='matching geometry'):
        p.nuclear_gradient()


def test_nuclear_gradient_rejects_partial_core_degeneracy():
    mc = optimized('Li 0 0 0; Li 0 0 12', canonicalize=True)
    p = fic_nevpt(mc, 3, nfrozen=1).properties().relaxed('casscf', mc=mc)
    with pytest.raises(ValueError, match='near-degenerate orbitals'):
        p.nuclear_gradient()


@pytest.mark.parametrize('reference', ['rhf', 'casscf'])
def test_gpu_gradient(reference, monkeypatch):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    from electrolites import _fic_nevpt_nuclear as nuclear

    mc = canonical() if reference == 'rhf' else optimized(canonicalize=True)
    args = dict(nfrozen=1, order=6, renormalize=True)
    cpu, gpu = [fic_nevpt(mc, backend=b, **args).properties().relaxed(reference, mc=mc)
                for b in ('cpu', 'gpu')]
    control = cpu.nuclear_gradient(by_order=True, components=True)
    kernels = []
    original = nuclear._contract

    def capture(xp, mol, density, pair, weighted):
        assert xp is cp
        assert all(isinstance(a, cp.ndarray) for a in (density, pair, weighted))
        kernels.append(pair.shape)
        return original(xp, mol, density, pair, weighted)

    monkeypatch.setattr(nuclear, '_contract', capture)
    actual = gpu.nuclear_gradient(by_order=True, components=True)
    assert_allclose(gpu.nuclear_gradient(), control['total'].sum(0), rtol=0, atol=2e-10)
    assert kernels == [(count,) + (mc.mol.nao,)*4 for count in (7, 1)]
    for key in control:
        assert_allclose(actual[key], control[key], rtol=0, atol=2e-10)
