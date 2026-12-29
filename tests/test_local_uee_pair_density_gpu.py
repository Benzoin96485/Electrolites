"""A100 neutral roots and the two unrestricted transition directions."""
import numpy as np
from numpy.testing import assert_allclose

from electrolites import local_uee_pair as ee
from test_local_ueom_pair_gpu import mf, refs, solver

__all__ = ['mf', 'refs', 'solver']


def test_absorption_device(refs):
    ref, _ = refs
    sp = ee.Space.from_reference(ref)
    data = []
    for backend in ('cpu', 'gpu'):
        p = ee.Problem(ref, mode='projected', backend=backend)
        roots = p.solve(sp, 2, properties='fixed_t', tol=1e-9, check_full=True)
        data.append((roots, roots.absorption))
    (x, a), (y, b) = data
    phase = np.sign(np.sum(x.right*y.right, axis=1))
    print(ref.missing, 'max Lambda', np.max(abs(a.lam-b.lam)),
          'max strengths', np.max(abs(a.f-b.f)))
    assert_allclose(a.f, b.f, atol=1e-9, rtol=0)
    assert_allclose(a.lam, b.lam, atol=1e-9, rtol=0)
    for name in ('dm_0k', 'dm_k0'):
        for u, v in zip(getattr(a, name), getattr(b, name)):
            assert_allclose(u, phase[:, None, None]*v, atol=1e-8, rtol=0)
    for name in ('mu_0k', 'mu_k0'):
        assert_allclose(getattr(a, name), phase[:, None]*getattr(b, name), atol=1e-8, rtol=0)
