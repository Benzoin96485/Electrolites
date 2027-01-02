"""Paramagnetic nuclear relaxation, independent spin and diffusion oracles."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.constants import Avogadro, hbar, mu_0
from scipy.integrate import quad, solve_bvp
from scipy.spatial.transform import Rotation

from benchmarks import pnmr_relaxation as bench
from benchmarks.aniso_dipolar_lattice import spin_only
from benchmarks.aniso_eseem import amidogen
from electrolites import aniso, magrelax, pnmr
from electrolites import pnmr_relaxation as pr

X, Y, Z = np.eye(3)
GN = pr.PROTON_G
RAD = 2*np.pi*1.e6
Noise = pr.ElectronicNoise


def test_transient_zfs_limits():
    spin = 3.5
    tau = 23.e-12
    delta2 = 1.7e19
    r = pr.transient_zfs([0., 1.e7], spin, tau_v_s=tau, delta2_s2=delta2)
    zero = 5./(delta2*(4*spin*(spin+1)-3)*tau)
    assert_allclose(r.t1_s[0], zero)
    assert_allclose(r.t2_s, [zero, (10/3)*zero])
    assert r.t1_s[1] > 1.e13*zero


def test_dilute_exchange_vs_complex_two_site_rate_matrix():
    t = 2.4e-6
    r = pr.solomon(.83, 2.5, distance_angstrom=3.4, rotation_s=3.1e-10,
                   electron=pr.ElectronTimes(1.e-8, .6e-8), residence_s=t)
    nu = 73000.
    out = r.inner_sphere(2, shift_hz=nu)
    # A very dilute solute with two identical bound waters. Compare the
    # derivative of the slow pole to the analytic first-order exchange result.
    concentration = .001
    frac = 2*concentration/55500
    a = frac/t/(1.-frac)
    for z, rate in [(r.r1, out.r1), (r.r2+2j*np.pi*nu, out.r2)]:
        m = np.array([[a, -1/t], [-a, 1/t+z]])
        exact = np.linalg.eigvals(m).real.min()/concentration
        assert_allclose(rate, exact, rtol=5.e-7)
    assert r.inner_sphere(2).r2 < out.r2
    assert r.inner_sphere(2, shift_hz=1.e14).r2 == pytest.approx(2/(55500*t))


def diffusion_integral(omega, tau, td):
    # Solution of the l=2 diffusion boundary problem on x=r/a >= 1.
    # g'(1)=0 at the reflecting sphere and g(infinity)=0.
    z = np.sqrt(td*(1/tau+1j*omega))

    def integrand(u):
        x = 1./u
        f = np.exp(-z*(x-1))*((z*x)**2+3*z*x+3)
        g = (1.-3*f/(z**3+4*z*z+9*z+9))/(z*z*x**3)
        return g.real/u

    return quad(integrand, 0., 1., epsabs=1.e-12, epsrel=1.e-12)[0]


def diffusion_bvp(omega, tau, td):
    # Numerically solve the rank-two radial equation in y=ln(r/a).
    # The far boundary uses the r^-3 asymptote already at r=500 a.
    z2 = td*(1./tau+1j*omega)

    def ode(y, u):
        return np.array([u[1], (6+z2*np.exp(2*y))*u[0]-u[1]-np.exp(-y)])

    def bc(left, right):
        return np.array([left[1], right[1]+3*right[0]])

    grid = np.linspace(0., np.log(500.), 127)
    solution = solve_bvp(ode, bc, grid, np.zeros((2, len(grid)), complex),
                         tol=2.e-9, max_nodes=8192)
    assert solution.success
    return (solution.sol.integrate(0., grid[-1])[0]+solution.y[0, -1]/3).real


def test_outer_sphere_direct_radial_quadrature():
    a, diffusion = 3.85e-10, 2.71e-9
    td = a*a/diffusion
    s = 3.5
    t1, t2 = 1.03e-9, .53e-9
    field = .47
    wi, we = GN*pr.MU_N*field/hbar, 2.*pr.MU_B*field/hbar
    j0 = diffusion_integral(0., t1, td)
    ji = diffusion_integral(wi, t1, td)
    je = diffusion_integral(we, t2, td)
    for w, tau, target in [(0., t1, j0), (wi, t1, ji), (we, t2, je)]:
        assert_allclose(diffusion_bvp(w, tau, td), target, atol=2.e-9)
    # At contact the dipole frequency is d. The radial volume measure in
    # units of the exclusion radius contributes 4 pi a^3 N_A per mM.
    d = mu_0/(4*np.pi)*(GN*pr.MU_N/hbar)*(2.*pr.MU_B)/a**3
    pref = 4*np.pi*a**3*Avogadro*td*d*d*s*(s+1)/15
    result = pr.outer_sphere(field, s, g=2., closest_angstrom=a*1.e10, diffusion_m2_s=diffusion,
                             electron=pr.ElectronTimes(t1, t2))
    assert_allclose(result.r1, 2*pref*(3*ji+7*je), rtol=1.e-11)
    assert_allclose(result.r2, pref*(4*j0+3*ji+13*je), rtol=1.e-11)
    zero = pr.outer_sphere(0., s, g=2., closest_angstrom=a*1.e10, diffusion_m2_s=diffusion,
                           electron=pr.ElectronTimes(t1, t1))
    assert_allclose(zero.r1, zero.r2)


@pytest.mark.parametrize('name,expected', [('PBA', (4.33676687, 2.40242314)),
                                           ('F2PBA', (4.23699831, 2.42693052))])
def test_gd_chelates_keep_discrepancy(name, expected):
    a, b = bench.gadolinium(name, 20.)
    assert_allclose([a.r1, b.r1], expected, rtol=2.e-7)
    measured, spread = bench.EXPERIMENT[name]
    assert a.r1 < measured
    assert measured+2*spread < a.r1+b.r1 < measured+3*spread
    c, d = bench.gadolinium(name, 20., sidebands=False, common_decay=True)
    assert abs((a.r1+b.r1)-(c.r1+d.r1)) < .012
    corners, radii = bench.sensitivity(name)
    assert corners[0] > measured+spread
    assert radii[0] > 3.
    lifetime = 55500*bench.PARAMETERS[name][0]*1.e-9
    target = 1./(lifetime+(1/a.r1-lifetime)*(radii/3.)**6)+b.r1
    assert_allclose(target, measured+spread*np.array([1., 0., -1.]))


@pytest.mark.parametrize('gn', [GN, -GN])
def test_signed_nuclear_frequency_and_circular_contact(gn):
    tau, t, b, a = 9.5e-11, .3, .627, .0042
    m = spin_only(.5)
    noise = Noise.exponential(m, a*m.spin, t, b*Z, correlation_s=tau)
    out = noise.rates(gn)
    omega_e = 2*aniso.MUB_CM*b*pr.ANGULAR
    ratio = np.exp(-2*aniso.MUB_CM*b/(aniso.KB_CM*t))
    prob = ratio/(1.+ratio)
    gap = abs(gn*pr.MU_N*b/hbar-a*RAD*(prob-.5))
    assert_allclose(out.axis, np.sign(gn)*Z)
    assert_allclose(out.frequency_hz, gap/(2*np.pi))
    assert_allclose(out.down/out.up, ratio**np.sign(gn))
    assert_allclose(out.r1, .5*(a*RAD)**2*tau/(1.+((omega_e+np.sign(gn)*gap)*tau)**2))
    assert_allclose(out.dephasing, (a*RAD)**2*prob*(1-prob)*tau)


@pytest.mark.parametrize('gn', [GN, -GN])
def test_solomon_and_contact_from_quantum_orientation_average(gn):
    # Independent fixed-site spin calculations. In the high-temperature
    # limit the rank-two orientational correlation contributes 1/tau_R.
    b = 1.1
    s, g = 1.5, 2.21
    tr, te, tm = 4.e-10, 2.e-10, 2.e-8
    d = 7.7
    contact = -.105
    bath = pr.solomon(b, s, g=g, distance_angstrom=d, rotation_s=tr, nuclear_g=gn,
                      electron=pr.ElectronTimes(te, te), residence_s=tm, contact_mhz=contact)
    model = spin_only(s, g)
    tc = 1/(1/te+1/tm+1/tr)
    reference = np.zeros(2)
    for axis, weight in zip(*aniso._sphere(7), strict=True):
        hyperfine = pr.point_dipole(model.moment, axis*d, gn)
        result = Noise.exponential(model, hyperfine, 1.e9, b*Z, correlation_s=tc).rates(gn)
        reference += weight*np.array([result.r1, result.r2])
    assert_allclose([bath.dipolar.r1, bath.dipolar.r2], reference, rtol=3.e-7)
    fc = Noise.exponential(model, contact*model.spin, 1.e9, b*Z, correlation_s=1/(1/te+1/tm))
    rates = fc.rates(gn)
    assert_allclose([bath.contact.r1, bath.contact.r2], [rates.r1, rates.r2], rtol=3.e-7)


def regression(source, operators, frequency, tau):
    """Direct solve in the full unsymmetrized density operator basis."""
    n = len(source.equilibrium)
    basis = np.eye(n*n).reshape(n*n, n, n)
    generator = np.stack([source.derivative(rho).ravel() for rho in basis], axis=1)
    p = np.diag(source.equilibrium)
    centered = np.stack([op-np.eye(n)*np.trace(op @ p) for op in operators])*RAD
    rhs = (centered @ p).reshape(3, n*n).T
    inverse = (1./tau-2j*np.pi*frequency)*np.eye(n*n)-generator
    integrated = centered.reshape(3, n*n).conj() @ np.linalg.solve(inverse, rhs)
    return integrated+integrated.conj().T


@pytest.mark.parametrize('grid', [None, magrelax.RamanGrid(.25, 42., 65)])
def test_degenerate_transitions_and_independent_quantum_regression(grid):
    rng = np.random.default_rng(750)
    n = 4
    a = rng.normal(size=(9, n, n))+1j*rng.normal(size=(9, n, n))
    a = a+a.conj().transpose(0, 2, 1)
    v, mu, hf = a[:3]*.035, a[3:6], a[6:]*.01
    energies = [0., 0., 8., 8.]
    model = magrelax.SpinPhononModel(energies, [5., 9., 13.], v, mu)
    source = model.secular(15., raman=grid)
    tau = 3.7e-9
    noise = Noise.from_secular(source, hf, decorrelation_s=tau)
    f = [0., 355.e6, -11.35e9, 8*pr.ANGULAR/(2*np.pi)]
    expected = np.stack([regression(source, hf, nu, tau) for nu in f])
    assert_allclose(noise.spectrum(f), expected, atol=1.e-9, rtol=1.e-10)
    assert np.min(np.linalg.eigvalsh(expected)) > 0.
    # Independent unitary gauges inside the two doublets.
    u = np.zeros((4, 4), complex)
    for sl in (slice(2), slice(2, 4)):
        u[sl, sl] = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]
    other = magrelax.SpinPhononModel(energies, model.frequency_cm, u.conj().T @ v @ u,
                                    u.conj().T @ mu @ u)
    changed = Noise.from_spin_phonon(other, u.conj().T @ hf @ u, 15., 0.*Z,
                                     decorrelation_s=tau, raman=grid)
    assert_allclose(changed.spectrum(f), expected, atol=1.e-9, rtol=1.e-10)


def test_rotation_shift_and_stationary_modes():
    m = spin_only(.5)
    s = m.spin
    a = np.einsum('ab,bij->aij', [[.03, .005, 0.], [0., -.15, .04], [-.07, .02, .08]], s)
    b = np.array([.421, -.206, .135])
    model = magrelax.SpinPhononModel([0., 0.], [3., 5., 9.], .002*s, m.moment)
    z = Rotation.from_rotvec([.2, -.51, .14]).as_matrix()
    rotated = magrelax.SpinPhononModel([0., 0.], model.frequency_cm, .002*s, m.rotated(z).moment)
    x = Noise.from_spin_phonon(model, a, 21., b, decorrelation_s=7.e-10)
    y = Noise.from_spin_phonon(rotated, np.einsum('ab,bij->aij', z, a), 21., z @ b,
                               decorrelation_s=7.e-10)
    assert_allclose(y.mean_rad_s, z @ x.mean_rad_s, atol=1.e-8)
    assert_allclose(y.spectrum(1.e8), z @ x.spectrum(1.e8) @ z.T, atol=1.e-11)
    first = x.rates(GN)
    second = y.rates(GN)
    assert_allclose(first.r1, second.r1)
    assert_allclose(first.r2, second.r2)
    assert_allclose(second.axis, z @ first.axis)
    # A scalar static field changes the mean, never the centered spectrum.
    shift = [.01, .02, 0.]
    extra = np.einsum('a,ij->aij', shift, np.eye(2))
    other = Noise.from_spin_phonon(model, a+extra, 21., b, decorrelation_s=7.e-10)
    assert_allclose(other.mean_rad_s-x.mean_rad_s, np.array(shift)*RAD, atol=1.e-9)
    assert_allclose(other.spectrum(1.e8), x.spectrum(1.e8), atol=1.e-10)
    assert np.linalg.norm(other.rates(GN).axis-first.axis) > 1.e-4
    # With no allowed electronic transfers the static fluctuation cannot
    # be recast as a zero-width Lorentzian with a finite Redfield rate.
    blocked = Noise.from_spin_phonon(model, a, 21., b, min_gap=5.)
    with pytest.raises(ValueError, match='undamped'):
        blocked.rates(GN)


def test_cas_nuclear_operators_and_shielding_consistency():
    r = amidogen()
    m = aniso.SpinOrbitModel.from_qdpt(r)
    a = pnmr.cas_hyperfine(r, 1, GN)
    assert_allclose(pnmr.cas_hyperfine(r, 1, -GN/2), -.5*a, atol=1.e-10)
    # Mean hyperfine shift differentiated with respect to a small field,
    # compared to the full thermodynamic response in the original basis.
    sigma = pnmr.cas_shielding(r, [1], 298.)[0, 0]
    numerical = []
    for axis in (X, Y, Z):
        shifts = [Noise.exponential(m, a, 298., sign*.01*axis, correlation_s=5.e-12).mean_rad_s
                  for sign in [1., -1.]]
        numerical.append(1.e6*(shifts[0]-shifts[1])/(.02*pr._gamma(GN)))
    assert_allclose(numerical, sigma, atol=.0002, rtol=2.e-6)
    out = Noise.exponential(m, a, 298., 9.4*Z, correlation_s=5.e-12).rates(GN)
    assert_allclose([out.r1, out.r2], [117512.9271, 70641.7944], rtol=2.e-5)
    assert out.mixing < .0004


def test_iron_raman_and_breakdown():
    x = bench.iron().rates(GN)
    y = bench.iron(intervals=400).rates(GN)
    assert_allclose([x.r1, x.r2], [3.8895381e-5, 114.19708947], rtol=2.e-7)
    assert_allclose([y.r1, y.r2], [7.2118366e-5, 59.42402175], rtol=2.e-7)
    assert x.r1 < y.r1 and x.r2 > y.r2
    with pytest.raises(ValueError, match='weak nuclear probe'):
        bench.iron(temperature=20., scale=1.).rates(GN)


def test_guards():
    with pytest.raises(ValueError):
        pr.transient_zfs(1., .5, delta2_s2=1.e18, tau_v_s=2.e-10)
    e = pr.ElectronTimes(1.e-9, .7e-9)
    for key, value in [('electron', pr.ElectronTimes(1., 0.)), ('nuclear_g', 0.), ('field_t', -1.),
                       ('distance_angstrom', 0.), ('spin', 1.2), ('rotation_s', np.nan)]:
        options = dict(field_t=.1, spin=1.5, rotation_s=1.e-9, electron=e, distance_angstrom=4.)
        options[key] = value
        with pytest.raises(ValueError):
            pr.solomon(**options)
    r = pr.solomon(.1, .5, rotation_s=1.e-9, electron=e, distance_angstrom=4.)
    with pytest.raises(ValueError):
        r.inner_sphere(1.)
    m = spin_only(.5)
    with pytest.raises(ValueError):
        pr.point_dipole(m.moment, 0*Z)
    with pytest.raises(ValueError):
        Noise.exponential(m, 1j*m.spin, 2., Z, correlation_s=1.e-10)
    with pytest.raises(ValueError, match='splitting is zero'):
        Noise.exponential(m, m.spin, 2., 0*Z, correlation_s=1.e-10).rates(GN)
