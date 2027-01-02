"""Independent thermal, time-domain and angular checks on solid-effect DNP."""
import numpy as np
import pytest
from scipy import constants
from scipy.linalg import block_diag, expm
from scipy.spatial.transform import Rotation

from electrolites import aniso, aniso_dnp as dnp, aniso_hyperfine_epr as hf
from electrolites.aniso_endor import MUB_MHZ_T
from electrolites.aniso_nuclear_bath import MU_N_MHZ_T
from electrolites.aniso_radical_pair import Radical


X, Y, Z = np.eye(3)
MU = 1.e6*constants.h/constants.k
ELECTRON = dnp.Bath(4., 2.5)
NUCLEAR = dnp.Bath(200., 10.)


def model(n=2., a=.38, e=100., t=.004):
    site = hf.Nucleus(.5, n/MU_N_MHZ_T, a*np.outer(Z, X))
    return dnp.SolidEffect(Radical(e/MUB_MHZ_T, (site,)), Z, t, ELECTRON, [NUCLEAR])


@pytest.mark.parametrize('n', [2., -2.])
def test_uncoupled_optical_bloch(n):
    s = model(n, 0.)
    f = np.array([101.4, 100., 101.4, 99.995])
    b1 = .0008
    sig = s.steady(f, b1, batch_size=3)
    pt = -np.tanh(MU*100/(2*.004))
    pn = np.tanh(MU*n/(2*.004))
    u = 1.+(2*np.pi*(f-100)*2.5)**2
    bloch = pt*u/(u+(2*np.pi*b1*100)**2*4*2.5)
    np.testing.assert_allclose(sig.electron, bloch, rtol=1.e-6)
    np.testing.assert_allclose(sig.nuclear, pn, rtol=1.e-6)
    np.testing.assert_allclose(sig.enhancement, 1., atol=3.e-12)
    # Resonant time-domain Bloch equation, independently solved in y,z.
    omega = 2*np.pi*100*b1
    a = np.array([[-1./2.5, -omega, 0.], [omega, -.25, pt/4], [0., 0., 0.]])
    t = [0., 3., .003, .3, 400.]
    expected = [(expm(a*x) @ [0., pt, 1.])[1] for x in t]
    sig = s.buildup(100., b1, t)
    np.testing.assert_allclose(sig.electron, expected, rtol=1.e-6)
    np.testing.assert_allclose(sig.enhancement, 1., atol=3.e-12)


@pytest.mark.parametrize('n', [2., -2.])
def test_mixed_thermal_and_solid_effect(n):
    s = model(n)
    # Conditional rotation by arctan(B/(2 nu_n)).
    q = np.hypot(n, .38/2)
    np.testing.assert_allclose(s.energies_mhz, [0., q, 100., 100.+q])
    np.testing.assert_allclose(s.thermal, [-np.tanh(MU*100/.008), n/q*np.tanh(MU*q/.008)],
                               rtol=1.e-6)
    assert abs(s.drive_mhz_t[0, -1]) == pytest.approx(50*.38/(2*q))
    freqs = [100.-q, 100.+q]
    np.testing.assert_allclose(s.steady(freqs, 0.).enhancement, 1.)
    sig = s.steady(freqs, .001)
    assert sig.enhancement[0, 0] > 1. and sig.enhancement[1, 0] < 0.
    for i, f in enumerate(freqs):
        evo = s.buildup(f, .001, [0., .001, 2., 8000.])
        np.testing.assert_allclose(evo.enhancement[0], 1.)
        np.testing.assert_allclose(evo.nuclear[-1], sig.nuclear[i], atol=1.e-10)
        np.testing.assert_allclose(evo.electron[-1], sig.electron[i], atol=1.e-10)


def test_field_sweep_reverses_lobes():
    r = Radical(100./MUB_MHZ_T, (hf.Nucleus(.5, 2./MU_N_MHZ_T, .38*np.outer(Z, X)),))
    obs = []
    for b in (100./102, 100./98):
        s = dnp.SolidEffect(r, b*Z, .004, ELECTRON, [NUCLEAR])
        obs.append(s.steady(100., .001).enhancement[0, 0])
    assert obs[0] < 0. < obs[1]


def test_covariance_and_balance_multiple_spins():
    rng = np.random.default_rng(13)
    g = np.diag([1.98, 2., 2.11])
    a, h = rng.normal(size=(2, 3, 3))
    q = hf.quadrupole(1., 1.2, .12)
    field = np.array([.5, -.3, 1.])
    results = []
    for r in (np.eye(3), Rotation.from_rotvec([.8, 1.3, -.4]).as_matrix()):
        sites = (hf.Nucleus(.5, 5.58, r @ a @ r.T), hf.Nucleus(1., -.62, r @ h @ r.T, r @ q @ r.T))
        s = dnp.SolidEffect(Radical(r @ g @ r.T, sites), r @ field, 1., ELECTRON, [NUCLEAR]*2,
                            microwave_axis=r @ Y)
        e = s.energies_mhz
        d = s.dissipator_us
        n = len(e)
        diag = np.arange(n)*(n+1)
        # Check every reverse pair, including mixed transitions.
        flux = d[np.ix_(diag, diag)]*s.populations
        np.testing.assert_allclose(flux, flux.T, atol=1.e-15)
        np.testing.assert_allclose(d[diag].sum(axis=0), 0., atol=1.e-15)
        np.testing.assert_allclose(d @ np.diag(s.populations).ravel(), 0., atol=1.e-15)
        sig = s.steady(MUB_MHZ_T*np.linalg.norm(field @ g)+np.array([-12., 0., 4.]), .00007)
        results.append(np.c_[sig.electron, sig.nuclear])
    np.testing.assert_allclose(*results, atol=1.e-10)


def test_complete_frequency_blocks_under_degenerate_basis_change():
    rng = np.random.default_rng(14)
    s = aniso._spin(.5)
    ops = np.array([[np.kron(x, np.eye(2)) for x in s], [np.kron(np.eye(2), x) for x in s]])
    e = np.repeat([0., 5.], 2)
    baths = [ELECTRON, NUCLEAR]
    d, gap = dnp._dissipator(e, 3., ops, [Z, Z], baths, 1.e-10)
    assert gap == 5.
    u = block_diag(*[np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]
                     for _ in range(2)])
    rotated, _ = dnp._dissipator(e, 3., u.conj().T @ ops @ u, [Z, Z], baths, 1.e-10)
    change = np.kron(u.conj().T, u.T)
    np.testing.assert_allclose(rotated, change @ d @ change.conj().T, atol=3.e-16)
    # Nuclear coherence transfer by a single electronic jump.
    assert d[1, 11].real == pytest.approx(.25/(1.+np.exp(-5./3)))


def test_full_static_degeneracy_inside_one_band():
    site = hf.Nucleus(.5, 2./MU_N_MHZ_T, 4.*np.outer(Z, Z))
    s = dnp.SolidEffect(Radical(100./MUB_MHZ_T, (site,)), Z, .004, ELECTRON, [NUCLEAR])
    assert s.energies_mhz[2] == s.energies_mhz[3]
    np.testing.assert_allclose(s.steady([100., 102.], 0.).enhancement, 1.)
    assert np.isfinite(s.steady([100., 102.], .005).enhancement).all()


def test_guards():
    with pytest.raises(ValueError):
        dnp.Bath(1., 2.1)
    s = model()
    for f, b in [([0.], 1.e-4), (40., 1.e-4), (100., -.1), (100., 1.), ([[100.]], .001)]:
        with pytest.raises(ValueError):
            s.steady(f, b)
    with pytest.raises(ValueError):
        s.steady(100., .001, backend='auto')
    with pytest.raises(ValueError):
        s.buildup(100., .001, -2.)
    with pytest.raises(ValueError):
        model(e=3.)
    with pytest.raises(ValueError):
        model(n=0.)
    with pytest.raises(ValueError):
        _ = model(t=1.e15).steady(100., .001).enhancement
    r = Radical(2., (hf.Nucleus(.5, 5., 0.),))
    with pytest.raises(ValueError):
        dnp.SolidEffect(r, Z, 1., ELECTRON, [])
    for kw in ({'microwave_axis': Z}, {'max_states': 3}):
        with pytest.raises(ValueError):
            dnp.SolidEffect(r, Z, 1., ELECTRON, [NUCLEAR], **kw)


@pytest.mark.parametrize('f', [48.01, 50., 52.03])
def test_lab_periodic_map(f):
    from benchmarks.aniso_dnp import laboratory, pair
    times = (4., 2.5, 200., 10.)
    s = pair(50., 2., .7, .0024, times, secular=.2)
    sig = s.steady(f, .08/50.)
    ref = laboratory(50., 2., .7, .2, .08, f, .0024, times)
    np.testing.assert_allclose(np.r_[sig.electron, sig.nuclear[0]], ref, atol=3.3e-5)


def test_powder_ratio_and_linear_polarization():
    # Scalar g and A are rotation invariant. Then make the hyperfine
    # anisotropic and sample the same quadrature by rotating the molecule.
    g = 100./MUB_MHZ_T
    f = np.array([100., 102.])
    for a in [np.eye(3), np.diag([.1, .4, 2.])]:
        def radical(r):
            return Radical(g, (hf.Nucleus(.5, 2./MU_N_MHZ_T, r @ a @ r.T),))
        def single(r):
            return dnp.SolidEffect(radical(r), Z, .001, ELECTRON, [NUCLEAR]).steady(f, .001)
        powder = dnp.powder(radical(np.eye(3)), 1., .001, ELECTRON, [NUCLEAR], f, .001, order=2)
        sigs = []
        for z, phi, chi in np.ndindex(2, 4, 2):
            angles = [chi*np.pi/2, -np.arccos((2*z-1)/np.sqrt(3)), -phi*np.pi/2]
            sigs.append(single(Rotation.from_euler('ZYZ', angles).as_matrix()))
        expected = np.mean([x.nuclear for x in sigs], axis=0)/np.mean([x.thermal[1] for x in sigs])
        np.testing.assert_allclose(powder.enhancement, expected, atol=1.e-10)
        if a[0, 0] == 1.:
            np.testing.assert_allclose(powder.enhancement, sigs[0].enhancement, atol=1.e-10)
        else:
            wrong = np.mean([x.enhancement for x in sigs], axis=0)
            assert np.max(abs(expected-wrong)) > 1.e-3
