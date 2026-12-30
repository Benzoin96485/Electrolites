"""AO derivatives of the spin, SOC, nucleus-orbit and explicit mixed terms."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.dkh_hfc import molecule
from electrolites._dkh_operator_grad import operator_derivatives
from electrolites.dkh_hfc import _Model
from electrolites.scalar_rel import ScalarHelper


def _check(mol, method, picture_change, site, magnetization, axes):
    # A reduced c makes the DKH2 odd blocks large enough to test separately.
    def build(m):
        return _Model(ScalarHelper(m, method, light_speed=5.7), picture_change)

    model = build(mol)
    static = model.terms(site, magnetization)
    actual = operator_derivatives(model, site, magnetization, axes)
    assert set(actual) == {'soc', 'noc', 'spin', 'mixed'}
    for key, d in actual.items():
        assert d.shape == (len(axes),) + static[key].shape
        assert d.dtype == static[key].dtype
        np.testing.assert_allclose(d, d.conj().swapaxes(-1, -2), atol=2.e-13, rtol=0.)
        if key in ('soc', 'noc'):
            assert not d.real.any()
    if model.order == 1:
        assert not actual['mixed'].any()
    else:
        assert np.max(abs(actual['mixed'])) > 1.e-5

    # Displace the contracted basis, nuclear charges and probe together.
    # Every static evaluation solves the free-particle eigenproblem anew.
    h = 1.e-4
    for i, direction in enumerate(axes):
        def terms(step):
            xyz = mol.atom_coords() + step*h*direction
            moved = mol.set_geom_(xyz, unit='Bohr', inplace=False)
            return build(moved).terms(site, magnetization)

        p, m, pp, mm = map(terms, (1, -1, 2, -2))
        for key, d in actual.items():
            expected = (8*(p[key] - m[key]) - pp[key] + mm[key])/(12*h)
            atol = 1.e-11 if key in ('soc', 'mixed') else 5.e-10
            np.testing.assert_allclose(d[i], expected, atol=atol, rtol=0.)


@pytest.mark.parametrize('method,pc,width,site,moment', [
    ('dkh1', None, 0., 0, 'point'),
    ('dkh2', 1, 3.17, 0, 1.9),
    ('dkh2', None, 0., 0, 'point'),
    ('dkh2', None, 3.17, 0, 'charge'),
    ('dkh2', 2, 3.17, 0, 'point'),
    ('dkh2', 2, 0., 2, 2.43),
])
def test_ao_derivatives(method, pc, width, site, moment):
    axes = np.random.default_rng(24).normal(size=(2, 3, 3))
    _check(molecule(width), method, pc, site, moment, axes)


def test_degenerate_momentum_and_cartesian_basis():
    mol = gto.M(atom='He 0 0 0; H 0 0 1.3', charge=2, spin=1, verbose=0, cart=True,
                unit='Bohr', basis={'He': [[1, [.8, 1.]], [2, [1.3, 1.]]],
                                    'H': [[0, [.5, 1.]]]})
    kinetic = ScalarHelper(mol)._build()[2].t
    assert min(np.diff(kinetic)) < 1.e-12
    # Move only the probe on the symmetry axis in a transverse direction.
    axes = np.array([[[.4, -.5, 0.], [0., 0., 0.]]])
    _check(mol, 'dkh2', 2, 0, 1.7, axes)


def test_cartesian_blocks_and_environment():
    model = _Model(ScalarHelper(molecule(3.17), light_speed=7.))
    axes = np.eye(9).reshape(-1, 3, 3)
    direction = np.array([[.25, -.1, .4], [0., 0., 0.], [1., -.3, .2]])
    projected = operator_derivatives(model, 1, 'charge', direction[None])
    mol = model.mol
    with mol.with_rinv_origin((.3, .2, .5)), mol.with_rinv_zeta(1.25):
        before = mol._env.copy()
        cart = operator_derivatives(model, 1, 'charge', axes)
        np.testing.assert_array_equal(mol._env, before)
    for name, d in cart.items():
        np.testing.assert_allclose(d.reshape(3, 3, *d.shape[1:]).sum(axis=0),
                                   0., atol=5.e-13)
        expected = np.tensordot(direction.ravel(), d, axes=1)
        np.testing.assert_allclose(projected[name][0], expected, atol=5.e-13, rtol=0.)


def test_independent_negative_and_positive_state_sums():
    from benchmarks.dkh_operator_grad import check

    result = check(2, 3.17, 1.9)
    assert min(result['orbital_norm'], result['direct_norm']) > 1.e-5
    for key in ('ao_soc', 'ao_noc', 'ao_mixed', 'orbital', 'direct', 'total'):
        assert result[key] < 2.e-10
