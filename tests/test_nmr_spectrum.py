"""NMR spectra against direct diagonalization in the full product basis and closed formulas."""
from functools import reduce

import numpy as np
import pytest

from electrolites import nmr_spectrum as ns

RNG = np.random.default_rng(5)


def matrices(spin):
    m = spin-np.arange(int(2*spin)+1)
    up = np.diag(np.sqrt(spin*(spin+1)-m[1:]*(m[1:]+1)), 1)
    return (up+up.T)/2, (up-up.T)/2j, np.diag(m)


def direct(nu, j, spins, larmor, observed):
    """All nuclei, complete I.I couplings, laboratory frame with frequencies larmor + nu."""
    n = len(spins)
    one = [np.eye(int(2*s)+1) for s in spins]
    ops = [[reduce(np.kron, one[:i]+[x]+one[i+1:]) for x in matrices(spins[i])] for i in range(n)]
    h = sum((larmor[i]+nu[i])*ops[i][2] for i in range(n)).astype(complex)
    for a in range(n):
        for b in range(a):
            h += j[a, b]*sum(x @ y for x, y in zip(ops[a], ops[b]))
    e, c = np.linalg.eigh(h)
    t = sum(ops[i][0]-1j*ops[i][1] for i in observed)
    w = abs(c.conj().T @ t @ c)**2
    spin = spins[observed[0]]
    w /= 2/3*spin*(spin+1)*len(h)
    f = e-e[:, None]-larmor[observed[0]]
    keep = w > 1e-9
    return f[keep], w[keep]


def compare(s, f, w, tol=1e-6):
    """Equal signals on a grid of Gaussian lines (1 Hz)."""
    x = np.linspace(f.min()-5, f.max()+5, 6001)
    a = sum(q*np.exp(-(x-p)**2) for p, q in zip(f, w))
    b = sum(q*np.exp(-(x-p*s.frequency)**2) for p, q in zip(s.shift, s.intensity))
    assert abs(a-b).max() < tol*max(1, a.max())


def test_two_spins_closed_form():
    dv, j, f0 = 30., 12., 100.
    s = ns.simulate('HH', [30, 30-dv/f0], {(0, 1): j}, reference=30., frequency=f0)
    d = np.hypot(dv, j)
    nu = dv/2*(1/(1-30e-6))
    x = nu+np.array([-d-j, -d+j, d-j, d+j])/2
    assert np.allclose(s.shift*f0, x, atol=2e-3)
    inner, outer = (1+j/d)/2, (1-j/d)/2
    assert np.allclose(s.intensity, [outer, inner, inner, outer], atol=1e-4)
    assert np.allclose(s.weights.sum(axis=0), 1)


@pytest.mark.parametrize('scale', [1., 20.])
def test_strong_coupling_of_five_spins(scale):
    delta = RNG.uniform(0, 2, 5)
    j = np.triu(RNG.uniform(-15, 15, (5, 5)), 1)
    j += j.T
    s = ns.simulate('HHHHH', -delta, j, frequency=20*scale, merge=0., threshold=0.)
    f, w = direct(delta*20*scale, j, [.5]*5, [0.]*5, range(5))
    compare(s, f, w)
    assert np.isclose(s.intensity.sum(), 5)
    assert np.allclose(s.weights.sum(axis=0), 1)


def test_equivalent_nuclei_are_composite_spins():
    """A3B2C with different couplings inside the groups, which must have no effect."""
    delta = np.array([1., 1, 1, 1.3, 1.3, 2.2])
    j = np.zeros((6, 6))
    j[:3, 3:5], j[:3, 5], j[3:5, 5], j[0, 1], j[3, 4] = 7., 1.5, -4., 13., -12.
    j[0, 2] = j[1, 2] = 13.
    j = np.triu(j)+np.triu(j).T
    s = ns.simulate('H'*6, -delta, j, frequency=30., equivalent=[(0, 1, 2), (3, 4)],
                    merge=0., threshold=0.)
    f, w = direct(delta*30, j, [.5]*6, [0.]*6, range(6))
    compare(s, f, w)
    assert np.allclose(s.weights.sum(axis=0), [3, 2, 1])
    # averages of unequal values
    d = np.array([.9, 1.1, 1., 1.25, 1.35, 2.2])
    k = j.copy()
    k[0, 3] = k[3, 0] = 10.
    k[1, 4] = k[4, 1] = 4.
    t = ns.simulate('H'*6, -d, k, frequency=30., equivalent=[(3, 4), (0, 1, 2)],
                    merge=0., threshold=0.)
    compare(t, f, w)


def test_other_isotopes():
    """Secular heteronuclear couplings: 1H next to 19F and two spins 1."""
    delta, j = np.array([1., 1.4, 2., 3., 3.]), np.zeros((5, 5))
    j[0, 1], j[0, 2], j[1, 2], j[0, 3:], j[1, 3:], j[2, 3:] = 9., 50., 20., 6., 3., 11.
    j += j.T
    iso = {'N': (14, 1., .403761)}
    for nucleus, seen in (('H', (0, 1)), ('F', (2,)), ('N', (3, 4))):
        s = ns.simulate(['H', 'H', 'F', 'N', 'N'], -delta, j, nucleus, frequency=60.,
                        coupled=('H', 'F', 'N'), equivalent=[(3, 4)], isotopes=iso, merge=0.,
                        threshold=0.)
        ratio = np.array([1, 1, 5.257736/5.58569468]+[.403761/5.58569468]*2)
        larmor = np.array([0, 0, 1e9, 2.5e9, 2.5e9])      # suppresses the non-secular part
        f, w = direct(delta*60*ratio, j, [.5, .5, .5, 1, 1], larmor, seen)
        compare(s, f, w, 1e-4)
        assert np.isclose(s.intensity.sum(), len(seen))
    s = ns.simulate(['H', 'H', 'F', 'N', 'N'], -delta, j, frequency=60.)
    assert len(s.shift) == 4                                  # decoupled: AB pattern


def test_first_order_multiplets():
    """Ethyl group at high field: 1:2:1 and 1:3:3:1."""
    j = np.zeros((5, 5))
    j[:3, 3:] = j[3:, :3] = 7.
    s = ns.simulate('H'*5, [31, 31, 31, 28, 28], j, reference=32., frequency=1e5,
                    equivalent=[(0, 1, 2), (3, 4)], merge=.1)
    assert np.allclose(s.intensity, [.75, 1.5, .75, .25, .75, .75, .25], atol=1e-3)
    assert np.allclose(s.shifts, np.array([1, 4])/(1-32e-6))
    assert np.allclose(np.diff(s.shift[:3])*1e5, 7, atol=1e-2)


def test_curve_and_shift():
    s = ns.simulate(['H', 'C', 'H'], [30., 100., 25.], {(0, 2): 5.}, reference=31.)
    for shape, tol in (('lorentzian', .02), ('gaussian', 1e-6)):
        x, y = s.curve(width=2., shape=shape)
        assert np.isclose(np.trapezoid(y, x), 2, atol=2*tol)
    s = ns.simulate('HH', [30., 25.], reference=31.)
    x, y = s.curve(np.linspace(-1, 9, 200001), width=2.)
    k = np.argmax(y)
    half = x[y > y[k]/2]
    half = half[abs(half-x[k]) < .02]
    assert np.isclose((half[-1]-half[0])*400, 2, atol=.05)
    # definition by frequencies: (nu - nu_ref)/nu_ref
    a, r = 20., 188.
    assert np.isclose(ns.chemical_shift(a, r), ((1-a*1e-6)/(1-r*1e-6)-1)*1e6, atol=1e-8)


def test_tensors_and_errors():
    t = np.array([np.diag([29., 30, 31]), np.diag([24., 25, 26])])
    assert np.allclose(ns.simulate('HH', t, reference=30.).shifts, [0, 5/(1-3e-5)])
    with pytest.raises(ValueError, match='symmetric'):
        ns.simulate('HH', [1, 2], [[0, 1], [2, 0]])
    with pytest.raises(ValueError, match='one element'):
        ns.simulate('HF', [1, 2], equivalent=[(0, 1)])
    with pytest.raises(ValueError, match='most once'):
        ns.simulate('HH', [1, 2], equivalent=[(0, 1), (1,)])
    with pytest.raises(ValueError, match='max_block'):
        ns.simulate('HHHH', [1, 2, 3, 4], np.ones((4, 4))*5, max_block=5)
    with pytest.raises(ValueError, match='no C atom'):
        ns.simulate('HH', [1, 2], nucleus='C')
    with pytest.raises(ValueError, match='width'):
        ns.simulate('HH', [1, 2]).curve(width=0)
