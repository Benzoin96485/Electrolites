"""Independent rigid-body and reduced-mass controls for harmonic modes."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data import nist

from electrolites._harmonic_modes import _normal_modes


@pytest.mark.parametrize("spring", [.7, -.7])
def test_signed_heteronuclear_stretch(spring):
    axis = np.array([1., 2., -2.])/3
    xyz = np.array([axis, 4*axis]) + [17., -1., .4]
    masses = np.array([1., 19.])
    direction = np.r_[axis, -axis]
    omega, vec = _normal_modes(xyz, masses, spring*np.outer(direction, direction))
    reduced = masses.prod()/masses.sum()*nist.AMU2AU
    reference = np.r_[np.sqrt(19.)*axis, -axis]/np.sqrt(20.)
    assert_allclose(omega, [np.sign(spring)*np.sqrt(abs(spring)/reduced)], rtol=1e-13)
    assert_allclose(abs(vec @ reference), [1.], rtol=1e-13)


@pytest.mark.parametrize("bend,count", [(0., 4), (1e-7, 4), (.3, 3)])
def test_internal_modes(bend, count):
    xyz = np.array([[-1., 0., 0.], [0., bend, 0.], [2., 0., 0.]])
    masses = np.array([16., 12., 18.])
    h = np.diag(np.repeat(masses, 3)*nist.AMU2AU)
    w, u = _normal_modes(xyz, masses, h)
    assert_allclose(w, np.ones(count), atol=1.e-13)
    assert_allclose(u @ u.T, np.eye(count), atol=1.e-13)
    weighted = u.reshape(count, 3, 3)*np.sqrt(masses)[None, :, None]
    assert_allclose(weighted.sum(axis=1), 0., atol=1.e-13)
    # For the rounded linear geometry the residual is of order bend.
    tol = 1e-6 if 0 < bend < 1e-6 else 1e-13
    assert_allclose(np.cross(xyz, weighted).sum(axis=1), 0., atol=tol)
