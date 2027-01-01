"""Independent positive-muon spin dynamics and unit checks."""
from itertools import product

import numpy as np
import pytest
from scipy import constants
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from benchmarks.aniso_musr import fluorite, moment_scale
from electrolites import aniso, aniso_hyperfine_epr as hf, aniso_musr as mu
from electrolites.aniso_endor import MUB_MHZ_T
from electrolites.aniso_nuclear_bath import MU_N_MHZ_T

X, Y, Z = np.eye(3)


def test_signed_precession():
    free = mu.Cluster()
    t = np.array([0., .001, 1.13, .4])
    for b in (.003, -.003):
        angle = 2*np.pi*mu.GAMMA_MU_MHZ_T*b*t
        np.testing.assert_allclose(free.polarization(t, b*Z), 1.)
        np.testing.assert_allclose(free.polarization(t, b*Z, preparation=X), np.cos(angle))
        p = free.polarization(t, b*Z, preparation=X, detector=Y)
        np.testing.assert_allclose(p, -np.sin(angle), atol=1.e-13)
    np.testing.assert_allclose(free.polarization(t, powder=True), 1.)
    assert free.second_moment_per_us2 == 0.


@pytest.mark.parametrize('b', [0., .02, -.12, 1.])
def test_muonium_longitudinal_decoupling(b):
    g, a = 2.0023, 4463.302776
    model = mu.Cluster.muonium(a, g=g)
    t = np.arange(31)*.000015
    delta = np.hypot(a, (g*MUB_MHZ_T+mu.GAMMA_MU_MHZ_T)*b)
    exact = 1.-(a/delta*np.sin(np.pi*delta*t))**2
    np.testing.assert_allclose(model.polarization(t, b*Z), exact, atol=1.e-13)


def test_one_fluorine_three_lines_si():
    # Lancaster et al., arXiv:0707.2761 p.3. SI dimensional check includes h.
    r, gamma = 1.15, 40.05
    a = constants.mu_0/(4*np.pi)*constants.h*gamma*mu.GAMMA_MU_MHZ_T*1.e36/r**3
    model = mu.Cluster.dipolar([mu.Site(.5, gamma)], [[0., 0., 0.], [0., 0., r]])
    t = np.linspace(0., 8., 301)
    phase = np.pi*a*t
    exact = (1+2*np.cos(phase)+np.cos(2*phase)+2*np.cos(3*phase))/6
    np.testing.assert_allclose(model.polarization(t, powder=True), exact, atol=2.e-6)
    assert model.second_moment_per_us2 == pytest.approx(.5*(2*np.pi*a)**2, rel=5.e-7)


def test_symmetric_f_mu_f_no_f_f():
    # Two equivalent I=1/2 spins couple to the muon, with the I=0 sector inert.
    a = .192
    pair = a*np.array([1., 1., -2.])
    model = mu.Cluster([mu.Site(.5, 40.)]*2, [(0, 1, pair), (2, 0, pair)])
    t = np.linspace(0., 10., 201)
    w, s = 2*np.pi*a*t, np.sqrt(3.)
    exact = (3+np.cos(s*w)+(1-1/s)*np.cos((3-s)*w/2)+(1+1/s)*np.cos((3+s)*w/2))/6
    np.testing.assert_allclose(model.polarization(t, powder=True), exact, atol=3.e-14)
    assert model.second_moment_per_us2 == pytest.approx((2*np.pi*a)**2)


def test_muonium_anisotropic_density_propagation():
    # Full density evolution with hand-built operators in (mu,e,n) order.
    rng = np.random.default_rng(31)
    g, a_mu, a_n, j = rng.normal(size=(4, 3, 3))
    q = np.diag([1.3, -.4, -.9])
    gn = -.61
    site = hf.Nucleus(1., gn, a_n, q)
    cluster = mu.Cluster.muonium(a_mu, g=g, nuclei=[site], extra_pairs_mhz=[(0, 2, j)])
    field = np.array([.001, .002, -.0004])
    m = np.array([np.kron(x, np.eye(6)) for x in aniso._spin(.5)])
    e = np.array([np.kron(np.kron(np.eye(2), x), np.eye(3)) for x in aniso._spin(.5)])
    n = np.array([np.kron(np.eye(4), x) for x in aniso._spin(1.)])
    h = np.zeros((12, 12), complex)
    for i in range(3):
        h -= field[i]*(mu.GAMMA_MU_MHZ_T*m[i]+gn*MU_N_MHZ_T*n[i])
        for k in range(3):
            h += MUB_MHZ_T*field[i]*g[i, k]*e[k]+q[i, k]*n[i] @ n[k]
            h += a_mu[i, k]*e[i] @ m[k]+a_n[i, k]*e[i] @ n[k]+j[i, k]*m[i] @ n[k]
    np.testing.assert_allclose(cluster.hamiltonian(field), h, atol=2.e-14)
    prep, detect = Rotation.from_rotvec([.25, .32, -.05]).as_matrix()[:2]
    rho = (np.eye(12)+2*np.einsum('a,aij->ij', prep, m))/12
    obs = 2*np.einsum('a,aij->ij', detect, m)
    t = [0., .2, .3, .25, .2]
    expected = []
    for delay in t:
        u = expm(-2j*np.pi*delay*h)
        expected.append(np.trace(obs @ u @ rho @ u.conj().T).real)
    modes = cluster.spectrum(field, preparation=prep, detector=detect)
    np.testing.assert_allclose(modes.evaluate(t), expected, atol=4.e-13)


def test_powder_is_trace_and_second_moment():
    rng = np.random.default_rng(9)
    j, k, h = rng.normal(size=(3, 3, 3))
    sites = [mu.Site(1., -1., [1., -2., 1.]), mu.Site(.5, 16.)]
    t = np.linspace(0., 2., 17)
    for coupling in (0., h):
        model = mu.Cluster(sites, [(1, 0, j), (0, 2, k), (1, 2, coupling)])
        modes = model.spectrum(powder=True)
        p = modes.evaluate(t)
        # A different exact quadrature for second-degree polynomials in the axes.
        axes = np.array(list(product([-1., 1.], repeat=3)))/np.sqrt(3.)
        independent = np.mean([model.polarization(t, preparation=v) for v in axes], axis=0)
        np.testing.assert_allclose(p, independent, atol=2.e-14)
        sigma2 = .5*np.sum(modes.amplitudes*(2*np.pi*modes.gaps_mhz)**2)
        assert model.second_moment_per_us2 == pytest.approx(sigma2, rel=1.e-12)


def test_fluorite_lattice_and_short_time():
    assert moment_scale(20) == pytest.approx(moment_scale(40), abs=5.e-8)
    assert round(moment_scale(40), 3) == .943
    assert round(moment_scale(40, .03), 3) == .937
    isolated = fluorite(scale=None)
    np.testing.assert_allclose(isolated.polarization([0., 1., 2.], powder=True)[0], 1.)
    assert isolated.second_moment_per_us2 == pytest.approx(1.9735, rel=.001)


def test_validation():
    f = mu.Site(.5, 40.)
    with pytest.raises(ValueError, match='max_states'):
        mu.Cluster([f]*11)
    with pytest.raises(ValueError):
        mu.Cluster([f], [(0, 1, 1.), (1, 0, 1.)])
    with pytest.raises(ValueError, match='spin'):
        mu.Cluster([mu.Site(.5, 1., [1., 2., 3.])])
    with pytest.raises(ValueError):
        mu.Cluster.dipolar([f], [X, X])
    with pytest.raises(ValueError):
        mu.Cluster.dipolar([mu.Site(1., np.eye(3))], [X, Z])
    c = mu.Cluster()
    for options in ({'powder': True, 'field_t': X}, {'powder': True, 'detector': X},
                    {'detector': Y+Z}, {'preparation': [0., 0., 0.]}, {'backend': 'unused'}):
        with pytest.raises(ValueError):
            c.spectrum(**options)
    for t in ([], [-.1], [np.nan], [1.j], [[1., 2.]]):
        with pytest.raises(ValueError):
            c.polarization(t)


def test_amidogen_kramers_proxy_scaling_and_gauge():
    from types import SimpleNamespace

    from benchmarks.aniso_eseem import ISOTOPES, amidogen
    from electrolites.kramers import kramers_tensors

    soc = amidogen()
    gn = {i: n.g_n for i, n in ISOTOPES.items()}
    moments = dict(gn)
    moments[1] = mu.GAMMA_MU_MHZ_T/MU_N_MHZ_T
    original = kramers_tensors(soc, atoms=[0, 1, 2], g_factors=gn)
    direct = kramers_tensors(soc, atoms=[0, 1, 2], g_factors=moments)
    spins = {0: .5, 2: .5}
    model = mu.Cluster.from_kramers(original, 1, spins=spins)
    reference = mu.Cluster.muonium(
        direct.hyperfine[1].matrix.T, g=direct.g.matrix,
        nuclei=[hf.Nucleus(.5, gn[i], direct.hyperfine[i].matrix.T) for i in spins])
    field = [.002, .001, -.0007]
    np.testing.assert_allclose(model.hamiltonian(field), reference.hamiltonian(field), atol=1.e-12)
    rot = Rotation.from_rotvec([.7, .4, -.3]).as_matrix()
    changed = SimpleNamespace(
        g=SimpleNamespace(matrix=direct.g.matrix @ rot), isotopes=direct.isotopes,
        hyperfine={i: SimpleNamespace(matrix=a.matrix @ rot) for i, a in direct.hyperfine.items()})
    transformed = mu.Cluster.from_kramers(changed, 1, spins=spins)
    t = [0., .003, .018, .2]
    np.testing.assert_allclose(model.polarization(t, field), transformed.polarization(t, field),
                               atol=2.e-12)
    with pytest.raises(ValueError, match='H proxy'):
        mu.Cluster.from_kramers(original, 0)
    with pytest.raises(ValueError, match='H proxy'):
        mu.Cluster.from_kramers(original, 1, spins={1: .5})
