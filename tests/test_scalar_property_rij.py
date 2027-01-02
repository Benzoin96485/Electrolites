"""Scalar RI-J reoptimized finite differences and input checks."""
import pytest

from benchmarks.scalar_property_rij import CASES, check, demo


@pytest.mark.parametrize('label', CASES)
def test_reoptimized(label):
    errors, = check(label).values()
    assert max(errors.values()) < 5.e-8


def test_missing_auxiliary():
    mf = demo.solve(0., pcm=None)
    mf.only_dfj = True
    with pytest.raises(NotImplementedError, match='fitted SCF'):
        demo.response(mf)
