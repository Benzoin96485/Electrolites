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

@pytest.mark.parametrize('p', [0., 1e-14, .011, .5, 1.])
def test_carbon_satellites(p):
    r = ns.simulate('HC', [0., 80.], {(0, 1): 125.}, frequency=500.,
                    coupled=['C'], abundance={'C': p}, threshold=0.)
    lines = np.array([p/2, 1-p, p/2])
    np.testing.assert_allclose(r.shift*500., np.array([-62.5, 0., 62.5])[lines > 0])
    np.testing.assert_allclose(r.intensity, lines[lines > 0], atol=0., rtol=2e-15)
    assert r.groups == [(0,)]
    np.testing.assert_allclose(r.weights[:, 0], r.intensity)


def test_spin_one_and_mixed_site_enrichment():
    # Every spin-1 spectator contributes shifts -J, 0 and J, or 0 when absent.
    p, q, j = .7, .15, 31.
    r = ns.simulate('HNN', [0., 20., 20.], {(0, 1): j, (0, 2): j},
                    coupled=['N'], equivalent=[(1, 2)], frequency=80.,
                    abundance={'H': .2, 'N': p, 2: q}, threshold=0.)
    ref = np.convolve([p/3, 1-2*p/3, p/3], [q/3, 1-2*q/3, q/3])
    np.testing.assert_allclose(r.shift*r.frequency, j*np.arange(-2, 3), atol=1e-10)
    np.testing.assert_allclose(r.intensity, .2*ref, atol=1e-14)


def test_isotopic_mixture_against_direct_diagonalizations():
    # Enumerate every spin-bearing subset independently with no composite spins.
    import itertools

    p = np.array([.24, .9, .57, 1., .15])
    nu = np.array([1., 1., 1., 1.76, 1.42])*30
    j = np.array([[0., 7., 7., 11., 3.],
                  [7., 0., 7., 11., 3.],
                  [7., 7., 0., 11., 3.],
                  [11., 11., 11., 0., -9.],
                  [3., 3., 3., -9., 0.]])
    f, w = [], []
    for which in itertools.product([False, True], repeat=5):
        prob = np.prod(np.where(which, p, 1-p))
        if prob:
            ix = np.flatnonzero(which)
            n = len(ix)
            x, y = direct(nu[ix], j[np.ix_(ix, ix)], [.5]*n, [0.]*n, range(n))
            f.extend(x)
            w.extend(prob*y)
    s = ns.simulate('H'*5, -nu/30, j, frequency=30., abundance=dict(enumerate(p)),
                    equivalent=[(0, 1, 2)], threshold=0., merge=1e-6)
    compare(s, np.array(f), np.array(w), tol=2e-8)
    np.testing.assert_allclose(s.weights.sum(axis=0), [p[:3].sum(), *p[3:]], atol=1e-13)
    np.testing.assert_allclose(s.intensity.sum(), p.sum(), atol=2e-14)


def test_large_equivalent_group_and_low_abundance():
    # A signed 64-bit multiplicity would overflow for 80 spin-half nuclei.
    from math import comb

    n = 80
    j = {(0, i+1): 10. for i in range(n)}
    r = ns.simulate('H'+'C'*n, np.zeros(n+1), j, coupled=['C'], frequency=100,
                    equivalent=[range(1, n+1)], threshold=0.)
    np.testing.assert_allclose(r.shift*100, 10*(np.arange(n+1)-n/2), atol=1e-12)
    np.testing.assert_allclose(r.intensity, [comb(n, k)/2**n for k in range(n+1)],
                               atol=0., rtol=1e-13)
    choices = ns._composite(1.5, [.037]*50)
    assert sum((2*f+1)*w for f, w in choices) == pytest.approx(1.)
    assert sum((2*f+1)*w*f*(f+1) for f, w in choices) == pytest.approx(1.5*2.5*50*.037)


def test_zero_and_empty_signals():
    for kwargs in [dict(abundance={'H': 0.}), dict(threshold=2.)]:
        r = ns.simulate('HH', [1., 3.], {(0, 1): 20.}, **kwargs)
        assert r.shift.shape == r.intensity.shape == (0,)
        assert r.weights.shape == (0, 2)
        ppm, y = r.curve()
        assert np.all(np.isfinite(ppm)) and not y.any()
        with pytest.raises(ValueError, match='shape'):
            r.curve(shape='box')
    r = ns.simulate('HHH', [0., 1., 2.], {(0, 1): 9., (1, 2): 5.}, abundance={1: 0.})
    np.testing.assert_allclose(r.weights, [[0., 0., 1.], [1., 0., 0.]])
    merged = ns.simulate('HH', [0., 0.], abundance={'H': .1}, threshold=.15)
    np.testing.assert_allclose(merged.intensity, [.2])


@pytest.mark.parametrize('abundance', [{0: np.nan}, {'N': .02}, {0: -1e-8}, {'H': 1.1},
                                       {1: .1}, [.2], {-1: .25}, {True: .5}, {0: [1]}])
def test_invalid_abundance(abundance):
    with pytest.raises(ValueError, match='abundance'):
        ns.simulate('HC', [0., 1.], abundance=abundance)


def test_guard_before_allocating_states(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('a basis was allocated before checking dimensions')

    monkeypatch.setattr(ns, '_lines', fail)
    with pytest.raises(ValueError, match='max_states'):
        ns.simulate('H'*50, np.zeros(50), np.ones((50, 50)))
    with pytest.raises(ValueError, match='max_block'):
        ns.simulate('H'*16, np.zeros(16), np.ones((16, 16)))
    for kw in (dict(reference=1e6), dict(threshold=-1.), dict(max_block=0),
               dict(max_states=2.5), dict(backend='other'), dict(equivalent=[(.2,)])):
        with pytest.raises(ValueError):
            ns.simulate('H', [1.], **kw)

def test_synthetic_ab_archive():
    import json

    from benchmarks import nmr_ab

    metrics = nmr_ab.compare(json.loads(nmr_ab.DATA.read_text()))
    assert metrics['position_error_ppm'] < 2e-12
    assert metrics['intensity_error'] < 2e-14
    assert (metrics['split'], metrics['isolated']) == (34, 3)
    assert metrics['orca_half_max_ppm'] < .005
    assert metrics['orca_full_min_ppm'] > .005

def test_conflicting_couplings_and_multi_character_symbol():
    for couplings in [{(0, 1): 3., (1, 0): 1.}, {(0, .5): 2.}]:
        with pytest.raises(ValueError, match='pair'):
            ns.simulate('HH', [0., 0.], couplings)
    s = ns.simulate(['H', 'Si'], [0., 0.], {(0, 1): 30.}, coupled='Si',
                    abundance={'Si': .1}, isotopes={'Si': (29, .5, -1.11)})
    np.testing.assert_allclose(s.intensity, [.05, .9, .05])
