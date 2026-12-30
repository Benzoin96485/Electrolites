"""Analytic Gaussian product benchmarks, independent of CUDA."""
import numpy as np
import pytest

from benchmarks.eri_sp import pair_case, primitive


@pytest.mark.parametrize('delta', [0., .0001, .0006, .0012, .0014, .002, .2, 2., 8.])
@pytest.mark.parametrize('omega', [0., .4, -.4])
def test_normalized_primitives(delta, omega):
    mol, *_, t = pair_case(delta)
    with mol.with_range_coulomb(omega):
        value = mol.intor('int2e')[1:5, 5, 0, 5]
    ref = primitive(delta, omega)
    np.testing.assert_allclose(value, ref, rtol=0., atol=2.e-14)
    if omega == 0. and 1.e-8 < t < 3.e-7:
        assert abs(ref-primitive(delta, limit=True)).max() > 1.e-10


def test_primitive_decomposition():
    full = primitive(.002)
    for w in (1.e-6, .03, 1., 50.):
        np.testing.assert_allclose(primitive(.002, w)+primitive(.002, -w), full,
                                   rtol=0., atol=1.e-16)
