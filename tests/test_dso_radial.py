"""A closed radial shell and tests of the two intersite Coulomb fields."""
import numpy as np
import pytest
from pyscf import gto
from scipy.special import erfc

from electrolites.nmr import dso_integral


def exact(exponents, vector):
    """Exact tensor for two normalized s primitives on the first site.

    The l=1 term of the other Coulomb potential, integrated against
    the angular unit vector, is (4 pi/3) B_hat min(r,R)/max(r,R)^2.
    Differentiate with respect to B, then integrate each radial piece.
    """
    r = np.linalg.norm(vector)
    n = vector/r
    gamma = exponents[:, None] + exponents
    norm = (2*exponents/np.pi)**.75
    inner = -np.expm1(-gamma*r*r)/(2*gamma*r**3)
    outer = np.exp(-gamma*r*r)/r-np.sqrt(np.pi*gamma)*erfc(np.sqrt(gamma)*r)
    eye = np.eye(3)
    return 4*np.pi/3*np.outer(norm, norm)*(
        (eye-3*np.outer(n, n))[:, :, None, None]*inner + eye[:, :, None, None]*outer)


@pytest.mark.parametrize('distance', [.5, 2., 16.])
def test_primitive_shell(distance):
    exponents = 10.**np.arange(-2, 7)
    mol = gto.M(atom='He 0 0 0', basis={'He': [[0, [e, 1.]] for e in exponents]}, verbose=0)
    a = np.zeros(3)
    b = distance*np.array([2., -1., 2.])/3
    ref = exact(exponents, b)
    env = mol._env.copy()
    for left, right in [(a, b), (b, a)]:
        value = dso_integral(mol, left, right, 100)
        np.testing.assert_allclose(value, ref, atol=2.e-10, rtol=2.e-12)
    np.testing.assert_array_equal(mol._env, env)
    with pytest.raises(ValueError, match='distinct'):
        dso_integral(mol, a, a)


@pytest.mark.parametrize('cart', [False, True])
@pytest.mark.parametrize('atom,basis', [
    ('H 0 0 0; H 0 0 .45', 'aug-cc-pvdz'),
    ('Br .1 .2 -.12; H .2 0 1.29', 'def2-svp')])
def test_dso_pair_order(cart, atom, basis):
    mol = gto.M(atom=atom, basis=basis, cart=cart, verbose=0)
    a, b = mol.atom_coords()
    ab = dso_integral(mol, a, b, 100)
    ba = dso_integral(mol, b, a, 100)
    np.testing.assert_allclose(ba.swapaxes(0, 1), ab, atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(dso_integral(mol, a, b, 160), ab, atol=2.e-10, rtol=0.)
