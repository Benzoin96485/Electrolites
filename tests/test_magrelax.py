"""Analytic, quadrature and invariance controls for I10 spin-phonon rates."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from electrolites import aniso
from electrolites.magrelax import RamanGrid, SpinPhononModel, rates

G = 4 * np.pi**2 * 29979245800.
T = np.array([1., 16., 31., 46., 61.])


def model(n=3, m=3):
    rng = np.random.default_rng(n)
    a = rng.normal(size=(m, n, n)) + 1j*rng.normal(size=(m, n, n))
    e = [0, 6.3, 22, 28, 39, 44][:n]
    return SpinPhononModel(e, np.arange(m)*15+10, .04*(a+a.transpose(0, 2, 1).conj()))


def two_level():
    v = np.zeros((3, 2, 2))
    v[0, 0, 1] = v[0, 1, 0] = .01
    v[1, 1, 1] = .2
    return SpinPhononModel([0, 15], [10, 25, 40], v)


def test_direct_channel():
    m = two_level()
    for r in m.sweep(T):
        t = r.total.temperature
        base = G * .01**2 * 5 / (np.pi * 50)
        assert_allclose(r.gap_rate, base / np.tanh(15/(2*aniso.KB_CM*t)))
        assert r.total is r.one_phonon and r.two_phonon is None
        assert_allclose(r.channels().upward, r.total.generator[1, 0])
        assert_allclose(r.channels().downward, r.total.generator[0, 1])
        assert r.channels().fraction(maximum=1) == 1.
        assert r.channels().fraction(minimum=10) == 0.
    assert m.rates(1, min_gap=15).gap_rate == 0
    v = m.coupling_cm
    for shape in ("lorentzian", "damped"):
        a = rates([0, 10], m.frequency_cm, v, 10, shape=shape)
        assert_allclose(a.gap_rate, G*.01**2 / (5*np.pi*np.tanh(5/(10*aniso.KB_CM))))
    tail = rates([0, 1e-7], m.frequency_cm, v, 10, min_gap=0, shape="damped")
    assert_allclose(tail.gap_rate, G*.01**2 * 4*10*aniso.KB_CM*10/(np.pi*10**3))


def test_channels_and_nonadditivity():
    m = model()
    gamma = np.array([5., 9., 20.])
    r = m.rates(7, fwhm=gamma, raman=RamanGrid(.5, 90, 90))
    c = r.channels()
    assert np.all(np.diff(c.activity) <= 0)
    p = r.total.equilibrium
    assert_allclose(c.activity, c.upward*p[c.lower] + c.downward*p[c.upper])
    assert_allclose(c.activity.sum(), -p @ r.one_phonon.generator.diagonal())
    assert 0 < c.fraction(maximum=1) < 1.
    w = np.zeros_like(r.total.generator)
    np.add.at(w, (c.lower, c.upper), c.downward)
    np.add.at(w, (c.upper, c.lower), c.upward)
    np.fill_diagonal(w, -w.sum(axis=0))
    assert_allclose(w, r.one_phonon.generator)
    assert_allclose(w + r.two_phonon.generator, r.total.generator)
    exact = np.sort(np.linalg.eigvals(-w - r.two_phonon.generator).real)[1]
    assert_allclose(r.gap_rate, exact, rtol=1e-13)
    assert exact - (r.one_phonon.gap_rate + r.two_phonon.gap_rate) > 1.e3
    for f, i in zip(*np.triu_indices(3, 1)):
        assert_allclose(r.raman_pairs(f, i).sum(), r.two_phonon.generator[f, i])


def test_field_basis_and_magnetic_correlation():
    rng = np.random.default_rng(609)
    m = model()
    q = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))[0]
    s = aniso._spin(1)
    op = aniso.GE*s
    h = np.diag(m.energies_cm)
    v = m.coupling_cm
    a = rng.normal(size=(3, 3, 3, 3)) + 1j*rng.normal(size=(3, 3, 3, 3))
    dm = .1*(a+a.conj().swapaxes(-1,-2))
    b = np.array([.21, -.16, .55])
    so = aniso.SpinOrbitModel(m.energies_cm, s, 0*s)
    model1 = SpinPhononModel.from_spin_orbit(so, m.frequency_cm, v, moment_derivative=dm)
    model2 = SpinPhononModel.from_hamiltonian(q @ h @ q.conj().T, m.frequency_cm,
                                             q @ v @ q.conj().T, moment=q @ op @ q.conj().T,
                                             moment_derivative=q @ dm @ q.conj().T)
    bh = np.einsum("i,ijk->jk", b, op)
    bv = np.einsum("i,aijk->ajk", b, dm)
    model3 = SpinPhononModel.from_hamiltonian(h + aniso.MUB_CM*bh, m.frequency_cm,
                                             v + aniso.MUB_CM*bv, moment=op)
    args = dict(raman=RamanGrid(1, 60, 80))
    first = model1.rates(5, field=b, **args)
    assert_allclose(first.total.energies_cm, so.levels(b)-so.levels(b)[0])
    moments = first.magnetic_moments
    assert_allclose(moments @ first.total.equilibrium, so.response(5, b).moment_mu_b)
    for other in (model2.rates(5, field=b, **args), model3.rates(5, **args)):
        assert_allclose(other.total.generator, first.total.generator, rtol=2e-13)
        assert_allclose(other.magnetic_moments, moments, atol=2e-13)
        assert_allclose(other.magnetic_correlation(b).weights, first.magnetic_correlation().weights)


@pytest.mark.parametrize("gap", [0., 1.2, 15., 29.7, 41.5, 57., 60.1])
def test_two_phonon_against_adaptive_integral(gap):
    # Only a diagonal vertex on the upper level and a flip vertex.
    # Directly integrate both signed frequencies for the diagonal vertex.
    lo, hi, t, eta = 1., 30., 23., .77
    kt = aniso.KB_CM*t

    def leg(w, nu):
        return ((w > 0) + 1/np.expm1(abs(w)/kt)) * 5 / (np.pi*((abs(w)-nu)**2+25))

    def fun(x):
        y = gap - x
        if not lo <= abs(y) <= hi:
            return 0.
        return leg(x, 25)*leg(y, 10) * (.01*.2*x/(x*x+eta**2))**2

    down = 0.
    for a, b in [(-hi, -lo), (lo, hi)]:
        cuts = [gap + u for u in [-hi, -lo, lo, hi] if a < gap+u < b]
        down += G * quad(fun, a, b, points=cuts, epsrel=2e-13, epsabs=1e-25)[0]
    m = two_level()
    r = rates([0, gap], m.frequency_cm, m.coupling_cm, t, raman=RamanGrid(lo, hi, 170, eta))
    assert_allclose(r.two_phonon.generator[0, 1], down, rtol=1e-10)
    assert_allclose(r.two_phonon.gap_rate, down*(1+np.exp(-gap/kt)), rtol=1e-10)
    pairs = r.raman_pairs()
    assert_allclose(pairs[1, 0], down, rtol=1e-10)
    assert np.count_nonzero(pairs) == int(down > 0)


def test_two_phonon_interference_with_complex_vertices():
    # A three-level bridge, two indistinguishable intermediate paths.
    # Opposite phases must cancel before squaring.
    v = np.zeros((2, 4, 4), complex)
    v[0, 0, 2:] = .04j
    v[1, 2:, 1] = (.1, -.1)
    v += v.conj().transpose(0, 2, 1).copy()
    args = dict(raman=RamanGrid(1., 38., 121))
    a = rates([0, 6.3, 22, 22], [10, 25], v, 14, **args)
    assert a.two_phonon.generator[0, 1] < 1e-25
    v[1, 3, 1] = v[1, 1, 3] = .1
    b = rates([0, 6.3, 22, 22], [10, 25], v, 14, **args)
    c = rates([0, 6.3, 22], [10, 25], v[:, :3, :3], 14, **args)
    assert c.two_phonon.generator[0, 1] > 10
    assert_allclose(b.two_phonon.generator[0, 1], 4*c.two_phonon.generator[0, 1])


@pytest.mark.parametrize("shape", ["lorentzian", "damped"])
def test_many_modes_and_order_invariance(shape):
    rng = np.random.default_rng(837)
    m = model(3, 19)
    perm = rng.permutation(19)
    nu = m.frequency_cm
    v = m.coupling_cm + rng.normal(size=(19, 1, 1))*np.eye(3)
    gamma = 1 + 5*rng.random(19)
    alt = SpinPhononModel(m.energies_cm, nu[perm], v[perm])
    args = dict(raman=RamanGrid(1 if shape == "lorentzian" else 0, 320., 170), shape=shape)
    r1 = m.sweep([2, 31], fwhm=gamma, **args)
    r2 = alt.sweep([2, 31], fwhm=gamma[perm], **args)
    for a, b in zip(r1, r2):
        assert_allclose(a.total.generator, b.total.generator, rtol=2e-13)
        for i in [1, 2]:
            # Direct amplitude tiles vs mode-contracted Gram matrices.
            pairs = a.raman_pairs(0, i)
            assert_allclose(pairs.sum(), a.two_phonon.generator[0, i], rtol=1e-13)
            assert_allclose(np.triu(pairs, 1), 0)
            original = (pairs + pairs.T)[np.ix_(perm, perm)]
            changed = b.raman_pairs(0, i)
            assert_allclose(original, changed + changed.T, rtol=4e-13)


def test_mode_order_diagnostic():
    m = two_level()
    p = [1, 0, 2]
    b = SpinPhononModel(m.energies_cm, m.frequency_cm[p], m.coupling_cm[p])
    for scheme in ("symmetric", "orca"):
        grid = RamanGrid(1., 300., 400, scheme=scheme)
        gaps = [a.rates(61, raman=grid).two_phonon.gap_rate for a in (m, b)]
        if scheme == "symmetric":
            assert_allclose(gaps, 72600.3, rtol=1e-4)
            assert_allclose(*gaps, rtol=2e-15)
        else:
            assert_allclose(gaps, [71274.8284, 64149.8447], rtol=5e-6)


def test_invalid_parameters():
    m = two_level()
    for kw in (dict(field=[0, 1, 0]), dict(fwhm=0), dict(fwhm=[1]),
               dict(raman=3), dict(raman=RamanGrid(0, 100, 1)), dict(shape="bad"),
               dict(min_gap=np.nan), dict(field=[1])):
        with pytest.raises(ValueError):
            m.rates(1, **kw)
    for ts in ([], 1, [0], [np.inf], [1j], [True]):
        with pytest.raises(ValueError):
            m.sweep(ts)
    for args in ((0, 0, 2), (1, 2, 0), (1, 2, 2., 1), (1, 2, 3, 0),
                 (0, 20, 4, 1, "orca"), (1, 20, 4, 1, "xyz"), (-1, 20, 4)):
        with pytest.raises(ValueError):
            RamanGrid(*args)
    for v in (m.coupling_cm[:, 0], m.coupling_cm * 1j, np.ones((3, 2, 2)) * np.nan):
        with pytest.raises(ValueError):
            SpinPhononModel([0, 2], [1, 2, 3], v)
    with pytest.raises(ValueError):
        SpinPhononModel([0, 2], [0, 2, 3], m.coupling_cm)
    with pytest.raises(ValueError):
        m.rates(1).raman_pairs()
    with pytest.raises(ValueError):
        m.rates(1).magnetic_correlation()
    with pytest.raises(ValueError):
        m.rates(1, min_gap=15).channels().fraction()
