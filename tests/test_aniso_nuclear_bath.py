"""Analytic, direct-product, wavefunction and spin-pair checks on bath coherence."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import physical_constants, mu_0, h
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from benchmarks.aniso_eseem import ISOTOPES, amidogen
from benchmarks.aniso_nuclear_bath import diamond, dipoles_khz, full_hahn, pseudospins
from electrolites import aniso, aniso_hyperfine_epr as hf, aniso_nuclear_bath as nb

B = np.array([.12, -.071, .37])
SPIN = aniso._spin(.5)
ZERO = np.zeros(3)
SITE = nb.Site(.5, -1.11, [[.08, -.07, .34], [.43, .29, -.15]])


def test_one_nucleus_exact_echo_and_free_induction():
    site = nb.Bath(B, [SITE])
    a, b = SITE.shifts_mhz-SITE.g_n*nb.MU_N_MHZ_T*B
    fa, fb = np.linalg.norm(a), np.linalg.norm(b)
    c = a @ b/(fa*fb)
    t = np.arange(143).reshape(13, 11)*.01
    ref = np.cos(np.pi*t*fa)*np.cos(np.pi*t*fb)+c*np.sin(np.pi*t*fa)*np.sin(np.pi*t*fb)
    np.testing.assert_allclose(site.coherence(t, pulses=0), ref, atol=2.e-13)
    hahn = 1-2*(1-c*c)*np.sin(.5*np.pi*t*fa)**2*np.sin(.5*np.pi*t*fb)**2
    np.testing.assert_allclose(site.coherence(t), hahn, atol=2.e-13)
    assert site.coherence(0., pulses=10240) == pytest.approx(1., abs=1.e-10)


def test_internuclear_dipoles_si_and_secular_projection():
    # Independent SI point dipole, including opposite signed moments.
    g = np.array([5.58569, -.56637])
    dr = np.array([-1.2, .6, .7])
    r = np.linalg.norm(dr)
    n = dr/r
    pref = mu_0/(4*np.pi)*physical_constants['nuclear magneton'][0]**2/h
    reference = pref*np.prod(g)/(r*1.e-10)**3*1.e-6*(np.eye(3)-3*np.outer(n, n))
    xyz = [ZERO, dr]
    i, j, tensor = nb.dipolar_pairs(g, xyz)[0]
    assert (i, j) == (0, 1)
    np.testing.assert_allclose(tensor, reference, rtol=2.e-6)
    z = [0., 0., 1.]
    rotations = Rotation.from_rotvec(np.outer(np.arange(7)*2*np.pi/7, z)).as_matrix()
    avg = np.mean(rotations @ tensor @ rotations.transpose(0, 2, 1), axis=0)
    secular = nb.dipolar_pairs(g, xyz, secular_axis=z)[0][2]
    np.testing.assert_allclose(secular, avg, atol=1.e-16)
    assert not nb.dipolar_pairs(g, xyz, cutoff_angstrom=r-.1)


def direct(times, h0, h1, pulses):
    # Explicit electron times bath propagator with the electron prepared along +x.
    n = len(h0)
    h = np.block([[h0, np.zeros_like(h0)], [np.zeros_like(h1), h1]])
    flip = np.kron([[0., 1.], [1., 0.]], np.eye(n))
    initial = np.kron(np.ones((2, 2)), np.eye(n))/(2*n)
    result = []
    for time in times:
        dt = time/(2*pulses) if pulses else time
        step = expm(-2j*np.pi*dt*h)
        u = step
        if pulses:
            for _ in range(pulses-1):
                u = step @ step @ flip @ u
            u = step @ flip @ u
        rho = u @ initial @ u.conj().T
        result.append(2*np.trace(rho[n:, :n] if pulses % 2 else rho[:n, n:]))
    return result


@pytest.mark.parametrize('pulses', [0, 1, 2, 5, 8])
def test_explicit_electron_and_two_nuclei(pulses):
    q = hf.quadrupole(1., 1.3, eta=.43)
    other = nb.Site(1., .4, [[.11, -.8, .4], [-.62, -.11, -.3]], q)
    j = np.array([[.27, -.3, .07], [.2, .1, -.4], [.19, -.07, -.1]])
    bath = nb.Bath(B, [SITE, other], pairs=[(1, 0, j.T)])
    i1 = np.array([np.kron(s, np.eye(3)) for s in SPIN])
    i2 = np.array([np.kron(np.eye(2), s) for s in aniso._spin(1.)])
    h = np.array([np.zeros((6, 6), complex)]*2)
    for k in range(3):
        for branch in range(2):
            for site, op in ((SITE, i1), (other, i2)):
                h[branch] += (site.shifts_mhz[branch][k]-nb.MU_N_MHZ_T*site.g_n*B[k])*op[k]
        for m in range(3):
            h += j[k, m]*i1[k] @ i2[m]+q[k, m]*i2[k] @ i2[m]
    t = np.array([0., .012, .08, .21, 1.31])
    expected = direct(t, *h, pulses)
    np.testing.assert_allclose(bath.coherence(t, pulses=pulses), expected, atol=1.e-13)


def test_subset_inversion_independent_recursion():
    # Include disconnected proper subsets, unlike the production algorithm.
    rng = np.random.default_rng(39)
    sites = [nb.Site(.5, 1., rng.normal(size=(2, 3))*.1) for _ in range(5)]
    pairs = [(i, j, .02*rng.normal(size=(3, 3)))
             for i, j in [(0, 1), (1, 2), (2, 3), (1, 3), (3, 4)]]
    bath = nb.Bath(B, sites, pairs=pairs)
    t = np.arange(9)*.03
    product = np.ones_like(t, complex)
    factors = {}
    for order in range(1, 6):
        for group in combinations(range(5), order):
            links = [(group.index(i), group.index(j), tensor)
                     for i, j, tensor in pairs if i in group and j in group]
            part = nb.Bath(B, [sites[i] for i in group], pairs=links)
            factor = part.coherence(t, order=None)
            for sub, lower in factors.items():
                if sub.issubset(group):
                    factor /= lower
            factors[frozenset(group)] = factor
            product *= factor
        np.testing.assert_allclose(bath.coherence(t, order=order), product, atol=2.e-13)
    np.testing.assert_allclose(product, bath.coherence(t, order=None), atol=2.e-13)


def test_singular_cluster_and_cancellation():
    # A single middle spin has zero FID at t=.5 us. The denominator
    # cancels identically in CCE3 or for a single isolated pair.
    active = nb.Site(.5, 1., [ZERO, [0., 0., 1.]])
    sites = [SITE, active, SITE]
    bath = nb.Bath(ZERO, sites, pairs=[(0, 1, .3), (1, 2, .4)])
    with pytest.raises(ArithmeticError, match='denominator'):
        bath.coherence(.5, order=2, pulses=0)
    with pytest.warns(RuntimeWarning, match='nonphysical'):
        raw = bath.coherence(.5000001, order=2, pulses=0)
    assert abs(raw) > 1.
    exact = bath.coherence(.5, order=None, pulses=0)
    assert abs(exact) <= 1.
    assert bath.coherence(.5, order=3, pulses=0) == pytest.approx(exact)
    bath = nb.Bath(ZERO, sites, pairs=[(0, 1, .3)])
    assert bath.coherence(.5, pulses=0) == pytest.approx(bath.coherence(.5, pulses=0, order=None))


def test_tensor_projection_field_geometry_and_gauge():
    a = np.array([[.5, .7, -.1], [.84, -.3, .5], [.9, .2, .3]])
    g = np.array([[2., .1, -.05], [0., 1.95, .2], [.03, .14, 2.3]])
    site = hf.Nucleus(.5, -.566, a)
    b = nb.Bath.from_tensors(.5, [site], B, g=g)
    axis = B @ g/np.linalg.norm(B @ g)
    shift = np.outer([-.5, .5], axis @ a)
    np.testing.assert_allclose(b.sites[0].shifts_mhz, shift)
    op = np.einsum('ab,aij->bij', a, SPIN)
    moment = np.einsum('ab,bij->aij', g, SPIN)
    u = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2.)
    s = u.conj().T @ SPIN @ u
    model = aniso.SpinOrbitModel([0., 0.], s, u.conj().T @ moment @ u-aniso.GE*s)
    c = nb.Bath.from_states(model, [hf.Nucleus(.5, -.566, u.conj().T @ op @ u)], B)
    np.testing.assert_allclose(c.sites[0].shifts_mhz, shift)
    np.testing.assert_allclose(b.projection.ratios, c.projection.ratios)
    with pytest.raises(ValueError, match='degenerate'):
        nb.Bath.from_tensors(.5, [site], ZERO)
    with pytest.raises(ValueError, match='mixing'):
        nb.Bath.from_tensors(.5, [site], 1.e-6*B, max_mixing=.1)


def test_12_carbon_clusters():
    np.testing.assert_allclose(dipoles_khz(), [.2367, .2367, .0759, 2.061, .1868, .1334], atol=.00007)
    tau = np.array([.2, 63., 111., 120., 172., 277.])
    bath = diamond()
    for n in [1, 16, 31]:
        t = 2*n*tau
        expected = [pseudospins(a, n) for a in tau]
        np.testing.assert_allclose(bath.coherence(t, pulses=n, order=1), 1., atol=1.e-12)
        np.testing.assert_allclose(bath.coherence(t, pulses=n), expected, atol=1.e-12)
    with pytest.raises(ValueError, match='4096'):
        bath.coherence(1., order=None)


def test_cas_hyperfine_bridge():
    soc = amidogen()
    bath = nb.Bath.from_qdpt(soc, ISOTOPES, B)
    assert len(bath.pairs) == 3
    t = np.arange(6)*.02
    np.testing.assert_allclose(bath.coherence(t, order=3), full_hahn(soc, B, t, False), atol=1.e-10)
    records = {k: SimpleNamespace(I=s.spin, g_N=s.g_n, Z=1 if k else 7)
               for k, s in ISOTOPES.items()}
    short = nb.Bath.from_qdpt(soc, records, B, cutoff_angstrom=1.2)
    assert set(short.pairs) == {(0, 1), (0, 2)}
    np.testing.assert_allclose(short.projection.ratios, bath.projection.ratios)
    with pytest.raises(ValueError, match='isotope'):
        nb.Bath.from_qdpt(soc, {1: records[0]}, B)


def test_validation():
    with pytest.raises(ValueError):
        nb.dipolar_pairs([1., 2.], [ZERO, ZERO])
    with pytest.raises(ValueError):
        nb.dipolar_pairs([1., 2.], [ZERO, B], secular_axis=B)
    with pytest.raises(ValueError):
        nb.Bath(B, [nb.Site(.5, 1., [B, B], [1., 2., 3.])])
    with pytest.raises(ValueError):
        nb.Bath(B, [SITE]*2, pairs=[(0, 1, 1.), (1, 0, 2.)])
    with pytest.raises(ValueError):
        nb.Bath(B, [nb.Site(.5, 1., np.ones((2, 3), complex))])
    bath = nb.Bath(B, [SITE]*4, pairs=[(0, 1, 1.), (1, 2, 2.), (2, 3, 1.)])
    for kw in (dict(max_clusters=2), dict(max_states=3), dict(pulses=.5),
               dict(order=0), dict(denominator_tol=-1.), dict(pulses=True)):
        with pytest.raises(ValueError):
            bath.coherence(.5, **kw)
    for t in (-1., np.nan, [], [1j]):
        with pytest.raises(ValueError):
            bath.coherence(t)
