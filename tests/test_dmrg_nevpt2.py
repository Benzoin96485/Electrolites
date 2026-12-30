"""Hamiltonian-action tests independent of the MPS library."""
from math import comb

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci

from electrolites import caspt2_gpu as cas
from electrolites import dmrg_nevpt2 as dn


@pytest.mark.parametrize('n, ne', [(3, (2, 1)), (4, (2, 2)), (4, (3, 2)), (4, (3, 3))])
def test_nonstationary_strings(n, ne):
    # No eigenstate identities are available for these vectors. More than
    # four active electrons also exercise the genuine five-body part.
    rng = np.random.default_rng(5314)
    c = rng.normal(size=tuple(comb(n, k) for k in ne))
    c /= np.linalg.norm(c)
    h = rng.normal(size=(n, n))
    h += h.T
    b = rng.normal(size=(2*n, n, n))
    b += b.transpose(0, 2, 1)
    g = np.einsum('xpq,xrs->pqrs', b, b)/n
    direct = fci.direct_spin1
    op = direct.absorb_h1e(h, g, n, ne, .5)
    hc = direct.contract_2e(op, c, n, ne)
    e = np.vdot(c, hc)
    r = hc-e*c
    target, _ = cas.host_dyall_strings(c, h, g, n, ne)
    action = cas.host_transition_strings(c+r, c, n, ne)['E', 'E', 'E']
    dm1, *high = direct.make_rdm1234(c, n, ne, reorder=False)
    d = dm1.T, *high
    left = dn._left_products(h, g, d)
    assert_allclose(left[-1], np.vdot(r, r), atol=1.e-10, rtol=1.e-12)
    assert_allclose(left[1], e, atol=2.e-12)
    result = dn._strings(g, d, left, action)
    assert target.keys() == result.keys()
    for key in target:
        assert_allclose(result[key], target[key], atol=2.e-11, rtol=0., err_msg=str(key))
    key = ('E', 'H', 'E', 'E')
    assert np.max(abs(dn._strings(g, d, left, d[2])[key] - target[key])) > .1

