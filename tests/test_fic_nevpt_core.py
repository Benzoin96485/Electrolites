"""Selection of a canonical partial frozen core after CASSCF relaxation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.fic_nevpt_core import CASES, isolate, partial_fields
from benchmarks.fic_nevpt_field import H2O
from benchmarks.fic_nevpt_relax import optimized
from electrolites._fic_nevpt_orbitals import _core_selection
from electrolites.fic_nevpt import fic_nevpt


@pytest.mark.parametrize('case', CASES)
def test_partial_fields(case):
    for report in partial_fields(*case):
        print(report)
        assert report['min_overlap'] > .999
        assert report['errors'][-1] < 5e-9


def test_core_rotation_only():
    report = isolate()
    print(report)
    assert_allclose(report['fixed'], 0., atol=1e-11)
    assert_allclose(report['slope'][:2], 0., atol=1e-11)
    assert abs(report['slope'][2]) > 1e-4
    assert report['errors'][-1] < 1e-9


def test_core_block_gauge_and_phase():
    mc = optimized(H2O, 3, 4, canonicalize=True)
    p = fic_nevpt(mc, 4, nfrozen=2).properties().relaxed('casscf', mc=mc)
    ref = p.eri_density(True, by_order=True)
    dm = p.make_rdm1(True, by_order=True)
    # Internal frozen rotations and a correlated core phase are arbitrary.
    mo = mc.mo_coeff.copy()
    mo[:, :2] = mo[:, :2] @ np.array([[.6, .8], [-.8, .6]])
    mo[:, 2] *= -1
    mc.mo_coeff = mo
    q = fic_nevpt(mc, 4, nfrozen=2).properties().relaxed('casscf', mc=mc)
    assert_allclose(q.eri_density(True, by_order=True), ref, atol=2e-9, rtol=0)
    assert_allclose(q.make_rdm1(True, by_order=True), dm, atol=2e-9, rtol=0)


def test_partial_boundary_gap_and_selection():
    gradient = np.zeros((4, 6, 6))
    with pytest.raises(ValueError, match='near-degenerate'):
        _core_selection(np.diag([-3., -1., -1.+1e-9]), gradient, 2, 1e-7)
    # Degeneracy inside one subspace is harmless.
    assert_allclose(_core_selection(np.diag([-3., -1., -1.]), gradient, 1, 1e-7), 0.)
    mc = optimized(canonicalize=True)
    mo = mc.mo_coeff.copy()
    mo[:, :2] = mo[:, :2] @ np.array([[.6, .8], [-.8, .6]])
    mc.mo_coeff = mo
    r = fic_nevpt(mc, 3, nfrozen=1)
    with pytest.raises(ValueError, match='canonical'):
        r.properties().relaxed('casscf', mc=mc).make_rdm1()


def test_gpu_partial_core():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    mc = optimized(H2O, 3, 4, canonicalize=True)
    results = [fic_nevpt(mc, 4, nfrozen=1, renormalize=True, backend=b)
               for b in ('cpu', 'gpu')]
    ref, device = [r.properties().relaxed('casscf', mc=mc) for r in results]
    assert_allclose(device.make_rdm1(True, by_order=True),
                    ref.make_rdm1(True, by_order=True), atol=2e-10, rtol=0)
    assert_allclose(device.eri_density(True, by_order=True),
                    ref.eri_density(True, by_order=True), atol=2e-10, rtol=0)


def test_dissociating_lithium_core_gap():
    mc = optimized('Li 0 0 0; Li 0 0 12', canonicalize=True)
    assert abs(mc.mo_energy[1] - mc.mo_energy[0]) < 1e-7
    p = fic_nevpt(mc, 3, nfrozen=1).properties()
    assert p.relaxed().casci_gap > 1e-4
    with pytest.raises(ValueError, match='near-degenerate orbitals'):
        p.relaxed('casscf', mc=mc).make_rdm1()


def test_full_active_no_independent_casscf_rotations():
    from pyscf import mcscf
    from benchmarks.fic_nevpt_relax import canonical

    mc = canonical('H 0 0 0; H 0 0 .74')
    complete = mcscf.CASSCF(mc._scf, 2, 2)
    complete.kernel()
    assert complete.converged
    r = fic_nevpt(complete, 4)
    p = r.properties()
    ref = p.relaxed()
    for name, state in [('rhf', mc), ('casscf', complete)]:
        q = p.relaxed(name, mc=state)
        assert_allclose(q.eri_density(True), ref.eri_density(True), atol=2e-11, rtol=0)
        assert_allclose(q.make_rdm1(True), ref.make_rdm1(True), atol=2e-11, rtol=0)
    assert np.isinf(q.orbital_gap)


def test_reject_constrained_orbitals():
    mc = optimized(canonicalize=True)
    p = fic_nevpt(mc, 4, nfrozen=1).properties()
    mc.frozen = [0]
    with pytest.raises(ValueError, match='constrained'):
        p.relaxed('casscf', mc=mc).make_rdm1()
