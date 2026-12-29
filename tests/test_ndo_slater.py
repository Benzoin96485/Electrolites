"""Independent quadrature and derivative checks of diatomic Slater overlaps."""
from math import factorial, sqrt

import numpy as np
import pytest
from scipy.special import lpmv, roots_laguerre, roots_legendre

from electrolites._ndo_slater import overlap_sp, sto_overlap


def _quad(na, nb, za, zb, la, lb, m, r):
    t, wt = roots_laguerre(42)
    y, wy = roots_legendre(48)
    a = .5*r*(za+zb)
    x = 1+t[:, None]/a
    ra = .5*r*(x+y)
    rb = .5*r*(x-y)
    wa = (x*y+1)/(x+y)
    wb = (x*y-1)/(x-y)

    def orbital(n, ang, zeta, radius, cosine):
        norm = (2*zeta)**(2*n+1)/factorial(2*n)
        norm *= (2*ang+1)*factorial(ang-m)/factorial(ang+m)
        return sqrt(norm)*radius**(n-1)*lpmv(m, ang, cosine)

    damp = np.exp(-za*ra-zb*rb+t[:, None])
    val = orbital(na, la, za, ra, wa)*orbital(nb, lb, zb, rb, wb)
    return .5*(.5*r)**3/a * (wt @ (damp*val*(x*x-y*y)) @ wy)


@pytest.mark.parametrize('a,b', [(1.35, 1.35), (1.6, .95), (.45, 7.01)])
@pytest.mark.parametrize('la,lb,m', [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0),
                                    (1, 1, 1), (0, 2, 0), (2, 1, 1), (2, 2, 0),
                                    (2, 2, 1), (2, 2, 2), (3, 2, 1), (3, 3, 3)])
def test_primitive(a, b, la, lb, m):
    args = (la+1, lb+2, a, b, la, lb, m)
    r = 4.12
    h = .00002
    s, ds = sto_overlap(*args, r)
    assert abs(s-_quad(*args, r)) < 2e-12
    assert abs(ds-(_quad(*args, r+h)-_quad(*args, r-h))/(2*h)) < 1e-9


def test_identical_hydrogens():
    for r in (.5, 1.4, 4., 20.):
        s, ds = overlap_sp(1, 1, (1., 0.), (1., 0.), r)
        assert abs(s[0, 0] - np.exp(-r)*(1+r+r**2/3)) < 1e-14
        assert abs(ds[0, 0] + np.exp(-r)*r*(1+r)/3) < 1e-14
        assert np.count_nonzero(s) == np.count_nonzero(ds) == 1


def test_invalid_shell():
    with pytest.raises(ValueError, match='n > l'):
        sto_overlap(1, 1, 1., 1., 1, 1, 1, 1.)
    with pytest.raises(ValueError, match='positive'):
        sto_overlap(1, 1, 1., 1., 0, 0, 0, 0.)
