"""Scalar ECP matrix derivatives, independent of the optional 3c driver."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, lib, scf

from benchmarks import ecp_contracted_gradient as minimal
from electrolites._scalar_ecp import ScalarECPGrad, ecp_bra, ecp_derivative_generator


@pytest.mark.parametrize('radius', [3., 3.12, 3.123, 3.5])
def test_contracted_ecp_derivative(radius):
    mol = minimal.molecule(radius)
    finite, _ = minimal.check(mol)
    assert abs(-ecp_bra(mol)()[2, 1, 2] - finite) < 1.e-10


@pytest.mark.parametrize('cart', [False, True])
def test_matrix_motion(cart):
    """Two ECP sites, one light atom, and all Cartesian directions."""
    mol = gto.M(atom='Au 0 .3 -.2; I .1 0 2.9; He 1.6 1.4 -.1',
                basis='def2-svp', cart=cart, verbose=0, parse_arg=False,
                ecp={'Au': 'def2-svp', 'I': 'def2-svp'})
    before = mol._ecpbas.copy()
    bra = ecp_bra(mol)
    assert_allclose(bra(), bra(0) + bra(1), atol=1.e-11, rtol=0.)
    assert_allclose(bra(2), 0., atol=0.)
    ecp = ecp_derivative_generator(mol)
    mf = scf.RHF(mol)
    grad = mf.nuc_grad_method()
    patched = lib.set_class(grad, (ScalarECPGrad, type(grad)))
    assert not isinstance(mf.nuc_grad_method(), ScalarECPGrad)
    hcore = patched.hcore_generator()
    assert_allclose(mol._ecpbas, before, atol=0.)
    xyz = mol.atom_coords()
    v = np.random.default_rng(422).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    h = .001
    moved = [mol.set_geom_(xyz+t*h*v, unit='Bohr', inplace=False) for t in (2, 1, -1, -2)]
    for generator, value in [(ecp, lambda m: m.intor('ECPscalar')), (hcore, mf.get_hcore)]:
        matrices = np.stack([generator(i) for i in range(mol.natm)])
        assert_allclose(matrices.sum(axis=0), 0., atol=1.e-9)
        analytic = np.einsum('ta,taij->ij', v, matrices)
        finite = np.einsum('t,tij->ij', [-1., 8., -8., 1.], [value(m) for m in moved])/(12*h)
        assert_allclose(analytic, finite, atol=2.e-8, rtol=0.)
    assert_allclose(mol._ecpbas, before, atol=0.)


def test_all_electron():
    mol = gto.M(atom='He 0 0 0', basis='sto3g', verbose=0, parse_arg=False)
    assert_allclose(ecp_bra(mol)(), 0., atol=0.)
    assert_allclose(ecp_derivative_generator(mol)(0), 0., atol=0.)
    grad = scf.RHF(mol).nuc_grad_method()
    expected = grad.hcore_generator()(0)
    patched = lib.set_class(grad, (ScalarECPGrad, type(grad)))
    assert_allclose(patched.hcore_generator()(0), expected, atol=0.)


@pytest.mark.parametrize('cart', [False, True])
def test_second_derivative(cart):
    from electrolites._scalar_ecp import ScalarECPHess, ecp_hessian_generator

    mol = gto.M(atom='Au 0 .3 -.2; I .1 0 2.9; He 1.6 1.4 -.1',
                basis='def2-svp', cart=cart, verbose=0, parse_arg=False,
                ecp={'Au': 'def2-svp', 'I': 'def2-svp'})
    ecp = mol._ecpbas.copy()
    atom = range(mol.natm)
    v = np.random.default_rng(8334).normal(size=(mol.natm, 3))
    v /= np.linalg.norm(v)
    h = .001
    points = [mol.set_geom_(mol.atom_coords()+t*h*v, unit='Bohr', inplace=False)
              for t in (2, 1, -1, -2)]

    def hcore(m):
        g = scf.RHF(m).nuc_grad_method()
        return lib.set_class(g, (ScalarECPGrad, type(g))).hcore_generator()

    mf = scf.RHF(mol)
    hess = mf.Hessian()
    driver = lib.set_class(hess, (ScalarECPHess, type(hess)))
    assert not isinstance(mf.Hessian(), ScalarECPHess)
    for second, first, tol in [
            (ecp_hessian_generator(mol), ecp_derivative_generator, 1.e-9),
            (driver.hcore_generator(), hcore, 2.e-8)]:
        terms = np.array([[second(i, j) for j in atom] for i in atom])
        assert_allclose(terms, terms.transpose(1, 0, 3, 2, 4, 5), atol=tol, rtol=0.)
        assert_allclose(terms, terms.swapaxes(-1, -2), atol=tol, rtol=0.)
        assert_allclose(terms.sum(axis=0), 0., atol=tol)
        if first is ecp_derivative_generator:
            from electrolites._scalar_ecp import _contract_second
            d = np.random.default_rng(2337).normal(size=(mol.nao, mol.nao))
            d = .5*(d+d.T)
            contracted = np.einsum('ijabpq,qp->ijab', terms, d)
            assert_allclose(_contract_second(mol, d), contracted, atol=1.e-9, rtol=0.)
        value = np.einsum('jb,ijabpq->iapq', v, terms)
        f = [[op(i) for i in atom] for op in map(first, points)]
        finite = np.einsum('t,tiapq->iapq', [-1., 8., -8., 1.], f)/(12*h)
        assert_allclose(value, finite, atol=tol, rtol=0.)
    assert_allclose(mol._ecpbas, ecp, atol=0.)


def test_multiple_centers_and_empty_potential():
    from electrolites._scalar_ecp import ecp_hessian_generator

    mol = gto.M(atom='Na 0 0 0; Cl 0 0 2.1; Na 0 .1 4.2; Cl .3 0 6.1',
                basis='lanl2dz', ecp='lanl2dz', verbose=0, parse_arg=False)
    hess = ecp_hessian_generator(mol)
    first = hess(0, 1)
    assert np.max(abs(first)) > 1.e-6
    assert_allclose(sum(hess(0, j) for j in range(4)), 0., atol=1.e-10)
    assert_allclose(hess(1, 0).swapaxes(0, 1), first, atol=1.e-11)
    mol._ecpbas = mol._ecpbas[:0]
    assert_allclose(ecp_hessian_generator(mol)(0, 1), 0., atol=0.)
