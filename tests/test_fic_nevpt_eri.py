"""Orders of the ERI derivative. All field energies use explicit determinants."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci

from benchmarks.fic_nevpt_eri import check, operator
from benchmarks.fic_nevpt_field import H2O, NH2, reference
from benchmarks.fic_nevpt_relax import canonical, optimized
from electrolites.fic_nevpt import fic_nevpt


@pytest.mark.parametrize('case', ['casci', 'excited', 'doublet', 'rhf', 'casscf'])
def test_eri_field(case):
    if case == 'casci':
        rep = check(reference(), order=7, nfrozen=1)
    elif case == 'excited':
        rep = check(reference(H2O, 3, 4, roots=2), root=1, nfrozen=1, order=4)
    elif case == 'doublet':
        rep = check(reference(NH2, 3, 3, spin=1), order=3, nfrozen=1)
    elif case == 'rhf':
        rep = check(canonical(), 'rhf', order=7, nfrozen=1, renormalize=True, step=5e-5)
    else:
        rep = check(optimized('Li 0 0 0; H 0 0 1.5'), 'casscf', order=4, nfrozen=1)
    print(case, rep)
    assert rep['energy_error'] < 1e-10
    assert rep['min_overlap'] > .999
    coarse, fine, extrapolated = rep['errors']
    assert fine < .4*coarse + 2e-8
    assert extrapolated < 2e-9


def test_pair_identity_changes_partition():
    mc = reference()
    rep = check(mc, shift=True, nfrozen=1, order=7)
    print(rep)
    assert rep['errors'][-1] < 5e-8
    n = mc.mol.nelectron
    assert_allclose(rep['slope'][0], n*(n-1)/2, atol=1e-11, rtol=0)
    assert abs(rep['slope'][2]) > 1e-5
    r = fic_nevpt(mc, 3, nfrozen=1)
    first = -r._space.coupling() / r._space.diag
    # A sector with k holes and l external particles gets a scalar
    # denominator shift (k+l+(k-l)^2)/2 under this perturbation.
    weights = dict(A=1, B=3, C=1, D=1, E=2, F=3, G=2, H=2)
    offset, expected = 0, 0.
    for name, count in r._space.class_dimensions.items():
        expected += weights[name] * np.sum(first[offset:offset+count]**2)
        offset += count
    assert_allclose(rep['slope'][2], expected, atol=1e-11, rtol=0)


def test_eri_density_symmetry_units_and_ao():
    mc = reference()
    r = fic_nevpt(mc, 4, nfrozen=1)
    p = r.properties().relaxed()
    # On a CASCI-only request the pair array is built lazily.
    d = p.make_rdm1()
    gamma = p.eri_density(by_order=True)
    assert_allclose(p.make_rdm1(), d, atol=1e-12, rtol=0)
    assert_allclose(gamma.sum(0), p.eri_density(), atol=1e-12)
    assert_allclose(gamma[1], 0., atol=0)
    assert_allclose(gamma, gamma.swapaxes(1, 2), atol=1e-13)
    assert_allclose(gamma, gamma.swapaxes(3, 4), atol=1e-13)
    assert_allclose(gamma, gamma.transpose(0, 3, 4, 1, 2), atol=1e-13)
    c = r.mo_coeff
    op = operator(mc)
    mo = np.einsum('ip,jq,kr,ls,ijkl->pqrs', c, c, c, c, op, optimize=True)
    ao = p.eri_density(True, by_order=True)
    expected = np.einsum('ipqrs,pqrs->i', gamma, mo) / 2
    assert_allclose(expected, np.einsum('ipqrs,pqrs->i', ao, op)/2, atol=1e-11)
    assert_allclose(expected, p.two_body(mo, by_order=True), atol=1e-12)
    assert_allclose(expected.sum(), p.two_body(op, ao_repr=True), atol=1e-12)
    batch = np.stack((op, 2*op, -op))[None]
    shape = expected[:, None, None] * np.array([1., 2., -1.])
    assert_allclose(p.two_body(batch, ao_repr=True, by_order=True), shape, atol=1e-12)
    gamma[:] = 0
    assert abs(p.eri_density()).max() > 1


def test_full_active_eri_limit_and_rejection():
    mc = reference('H 0 0 0; H 0 0 .74')
    r = fic_nevpt(mc, 4)
    p = r.properties().relaxed()
    op = operator(mc)
    c = r.mo_coeff
    mo = np.einsum('ip,jq,kr,ls,ijkl->pqrs', c, c, c, c, op)
    direct = fci.direct_spin1.make_rdm12(mc.ci, 2, mc.nelecas)[1]
    assert_allclose(p.two_body(mo), .5*(direct*mo).sum(), atol=1e-12)
    assert_allclose(p.eri_density(by_order=True)[1:], 0., atol=1e-15)
    with pytest.raises(NotImplementedError, match='real'):
        p.two_body(op.astype(complex))
    with pytest.raises(ValueError, match='eightfold'):
        p.two_body(np.arange(16).reshape((2,)*4))
    with pytest.raises(ValueError, match='eightfold'):
        p.two_body(op[0])
    with pytest.raises(ValueError, match='finite'):
        p.two_body(op * np.nan)
    with pytest.raises(MemoryError, match='max_memory'):
        r.properties().relaxed(max_memory=1e-5).eri_density(True)


@pytest.mark.parametrize('source', ['casci', 'rhf', 'casscf'])
def test_integral_scaling(source):
    """Scaling h and g together scales every electronic increment."""
    mc = optimized('Li 0 0 0; H 0 0 1.5') if source == 'casscf' else canonical()
    r = fic_nevpt(mc, 5, nfrozen=1, renormalize=True)
    p = r.properties().relaxed(source, mc=None if source == 'casci' else mc)
    two = p.two_body(mc.mol.intor('int2e'), ao_repr=True, by_order=True)
    one = p.one_body(mc.get_hcore(), ao_repr=True, by_order=True)
    expected = np.r_[r.e_ref - mc.energy_nuc(), r.energies[1:]]
    assert_allclose(one + two, expected, atol=2e-10, rtol=0)


@pytest.mark.parametrize('source', ['casci', 'rhf', 'casscf'])
def test_gpu_eri_density(source):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    mc = optimized('Li 0 0 0; H 0 0 1.5') if source == 'casscf' else canonical()
    args = dict(reference=source, mc=None if source == 'casci' else mc)
    results = [fic_nevpt(mc, 5, nfrozen=1, backend=b, renormalize=True)
               for b in ('cpu', 'gpu')]
    host, device = [r.properties().relaxed(**args) for r in results]
    ref = host.eri_density(True, by_order=True)
    actual = device.eri_density(True, by_order=True)
    print(source, abs(ref - actual).max())
    assert_allclose(ref, actual, atol=2e-10, rtol=0)
    op = operator(mc)
    assert_allclose(host.two_body(op, ao_repr=True), device.two_body(op, ao_repr=True),
                    atol=1e-10, rtol=0)
