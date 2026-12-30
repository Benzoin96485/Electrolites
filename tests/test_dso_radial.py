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


def test_off_axis_moment_order():
    """Contract the two vector potentials directly on a third, tight site."""
    from pyscf import scf
    from pyscf.data import nist
    from electrolites.nmr import spin_spin

    z = 32.
    mol = gto.M(atom='He 0 0 0; H 2 .1 .37; H -.6 1.7 .9', unit='bohr', charge=2,
                basis={'He': [[0, [z, 1.]]], 'H': [[0, [128., 1.]]]}, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    assert mf.converged
    np.testing.assert_allclose(mf.make_rdm1(), np.diag([2., 0., 0.]), atol=5.e-14, rtol=0.)
    x, w = np.polynomial.hermite.hermgauss(14)
    r = np.array(np.meshgrid(x, x, x)).reshape(3, -1).T/np.sqrt(2*z)
    weights = np.prod(np.meshgrid(w, w, w), axis=0).ravel()/np.pi**1.5

    def potential(a):
        rel = r - mol.atom_coord(a)
        return np.cross(np.eye(3)[:, None], rel)/np.linalg.norm(rel, axis=1)[None, :, None]**3

    energy = 2*np.einsum('xgi,ygi,g->xy', potential(1), potential(2), weights)
    scale = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    k = energy*scale/nist.NUC_MAGNETON**2*1.e-19
    assert np.max(abs(k-k.T)) > 1.e-3
    calc = spin_spin(mf, [(1, 2), (2, 1)], terms=['dso'])
    np.testing.assert_allclose(calc['K']['dso'], [k, k.T], atol=2.e-11, rtol=0.)
