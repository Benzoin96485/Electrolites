"""Orbital adjoints of FIC-NEVPT for static real symmetric operators."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.fic_nevpt_field import BEH2, H2O, NH2
from benchmarks.fic_nevpt_relax import canonical, check, external_operator, optimized
from electrolites import _fic_nevpt_orbitals as orb
from electrolites.fic_nevpt import fic_nevpt


@pytest.mark.parametrize('atom,ncas,ne,root,frozen,order,renorm', [
    (BEH2, 2, 2, 0, 0, 7, False),
    (BEH2, 2, 2, 0, 1, 7, True),
    (H2O, 3, 4, 1, 1, 4, False),
    (H2O, 4, 4, 0, 2, 3, False),
])
def test_rhf_finite_field(atom, ncas, ne, root, frozen, order, renorm):
    mc = canonical(atom, ncas, ne, root)
    rep = check(mc, external_operator(mc), reference='rhf', order=order, root=root,
                renormalize=renorm, nfrozen=frozen)
    print(rep)
    assert rep['min_overlap'] > .9999
    assert rep['response'] > 1e-5
    coarse, fine, extrapolated = rep['errors']
    assert fine < .4*coarse + 1e-8
    assert extrapolated < 5e-8


def test_rhf_subspace_rotation_and_freezing():
    mc = canonical()
    r = fic_nevpt(mc, 4, nfrozen=1)
    p = r.properties().relaxed('rhf', mc=mc)
    full = p.make_rdm1(True, by_order=True)
    dm = p.make_rdm1(by_order=True)
    assert np.max(abs(dm[2:, 0])) > 1e-7
    assert_allclose(full, full.transpose(0, 2, 1), atol=1e-13)
    assert_allclose(dm.trace(axis1=1, axis2=2), np.r_[mc.mol.nelectron, np.zeros(4)],
                    atol=1e-11)
    assert_allclose(p.dipole(), p.dipole([.1, -.2, .3]), atol=1e-11)
    assert p.orbital_gap > 1e-5
    rng = np.random.default_rng(943)
    mo = mc.mo_coeff.copy()
    for part in (slice(2, 4), slice(4, 7)):
        n = mo[:, part].shape[1]
        mo[:, part] = mo[:, part] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    mc.kernel(mo)
    rotated = fic_nevpt(mc, 4, nfrozen=1).properties().relaxed('rhf', mc=mc)
    assert_allclose(rotated.make_rdm1(True, by_order=True), full, atol=1e-9, rtol=0)


def test_rhf_reject_mismatched_or_noncanonical():
    mc = canonical()
    p = fic_nevpt(mc, 3, nfrozen=1).properties()
    with pytest.raises(ValueError, match='reference'):
        p.relaxed('uhf', mc=mc)
    with pytest.raises(ValueError, match='matching mc'):
        p.relaxed('rhf')
    with pytest.raises(ValueError, match='matching mc'):
        p.relaxed('casci', mc=mc)
    bad = copy(mc)
    bad._scf = copy(mc._scf)
    bad._scf.converged = False
    with pytest.raises(ValueError, match='converged'):
        p.relaxed('rhf', mc=bad).make_rdm1()
    bad._scf.converged = True
    bad._scf.mo_coeff = mc._scf.mo_coeff.copy()
    bad._scf.mo_coeff[:, :2] = bad._scf.mo_coeff[:, :2] @ np.array([[.6, .8], [-.8, .6]])
    with pytest.raises(ValueError, match='canonical RHF'):
        p.relaxed('rhf', mc=bad).make_rdm1()
    # Both core orbitals are doubly occupied. A rotation across the
    # frozen/correlated split now changes the orbital selection.
    mo = mc.mo_coeff.copy()
    mo[:, :2] = mo[:, :2] @ np.array([[.6, .8], [-.8, .6]])
    mc.kernel(mo)
    bad = fic_nevpt(mc, 3, nfrozen=1)
    with pytest.raises(ValueError, match='subspaces'):
        bad.properties().relaxed('rhf', mc=mc).make_rdm1()


def test_adjoint_singular():
    with pytest.raises(ValueError, match='near-singular'):
        orb._adjoint(np.diag([1., 1e-10]), np.ones((4, 2)), 1e-7, 'RHF')


@pytest.mark.parametrize('reference', ['rhf', 'casscf'])
def test_orbital_gpu(monkeypatch, reference):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    mc = canonical() if reference == 'rhf' else optimized()
    f = 1 if reference == 'rhf' else 0
    cpu, gpu = [fic_nevpt(mc, 5, nfrozen=f, backend=backend).properties()
                for backend in ('cpu', 'gpu')]
    expected = cpu.relaxed(reference, mc=mc).make_rdm1(True, by_order=True)
    original = orb._pair
    counts = []

    def inspect(xp, left, right, one):
        assert xp is cp
        for x in (left, right, one):
            assert isinstance(x, cp.ndarray)
        counts.append(1)
        return original(xp, left, right, one)

    monkeypatch.setattr(orb, '_pair', inspect)
    actual = gpu.relaxed(reference, mc=mc).make_rdm1(True, by_order=True)
    print(len(counts), abs(actual-expected).max())
    assert len(counts) >= 5
    assert_allclose(actual, expected, atol=2e-10, rtol=0)


def test_rhf_selection_degeneracy():
    """One member of the Be valence p triplet cannot define an isolated RHF subspace."""
    mc = canonical('Be 0 0 0', 2, 2)
    assert np.ptp(mc._scf.mo_energy[-3:]) < 1e-10
    with pytest.raises(ValueError, match='same-occupation'):
        fic_nevpt(mc, 3).properties().relaxed('rhf', mc=mc).make_rdm1()
    mc = canonical('Be 0 0 0', 4, 2)
    p = fic_nevpt(mc, 3).properties().relaxed('rhf', mc=mc)
    block = p.make_rdm1()[-3:, -3:]
    assert_allclose(block, np.eye(3) * block.trace()/3, atol=1e-10, rtol=0)
    assert_allclose(p.dipole(), 0., atol=1e-11)


@pytest.mark.parametrize('atom,ncas,ne,order,norm,frozen', [
    (BEH2, 2, 2, 7, False, 0),
    ('Li 0 0 0; H 0 0 1.5', 2, 2, 4, True, 1),
    (H2O, 3, 4, 4, False, 0),
    (NH2, 3, 3, 3, False, 0),
])
def test_casscf_finite_field(atom, ncas, ne, order, norm, frozen):
    mc = optimized(atom, ncas, ne)
    report = check(mc, external_operator(mc), reference='casscf', order=order,
                   nfrozen=frozen, renormalize=norm)
    print(report)
    assert report['min_overlap'] > .9999
    assert report['response'] > 1e-6
    coarse, fine, extrapolated = report['errors']
    assert fine < .4*coarse + 2e-8
    assert extrapolated < 5e-8


def test_casscf_reject_partial_core_and_nonstationarity():
    mc = optimized()
    p = fic_nevpt(mc, 3, nfrozen=1).properties()
    with pytest.raises(ValueError, match='split'):
        p.relaxed('casscf', mc=mc).make_rdm1()
    # A valid CASCI eigenvector at RHF orbitals is nonstationary here.
    fixed = canonical()
    r = fic_nevpt(fixed, 3)
    with pytest.raises(ValueError, match='stationary'):
        r.properties().relaxed('casscf', mc=mc).make_rdm1()
    with pytest.raises(ValueError, match='single-state'):
        r.properties().relaxed('casscf', mc=fixed).make_rdm1()


def test_casscf_reference_variation_and_rotation():
    from pyscf.fci.addons import transform_ci_for_orbital_rotation

    mc = optimized()
    r = fic_nevpt(mc, 4)
    p = r.properties().relaxed('casscf', mc=mc)
    dm = p.make_rdm1(True, by_order=True)
    # The stationary reference has zero orbital contribution at order zero.
    assert_allclose(dm[0], mc.make_rdm1(), atol=1e-10, rtol=0)
    assert_allclose(p.dipole(), p.dipole([-.1, .2, .3]), atol=1e-10)
    assert p.orbital_gap > 1e-7
    rotation = np.array([[.6, .8], [.8, -.6]])
    mc.mo_coeff = mc.mo_coeff.copy()
    mc.mo_coeff[:, 2:4] = mc.mo_coeff[:, 2:4] @ rotation
    mc.ci = transform_ci_for_orbital_rotation(mc.ci, mc.ncas, mc.nelecas, rotation)
    q = fic_nevpt(mc, 4).properties().relaxed('casscf', mc=mc)
    assert_allclose(q.make_rdm1(True, by_order=True), dm, atol=1e-9, rtol=0)
