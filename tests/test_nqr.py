"""Nuclear-quadrupole spectra checked in both frequency and time domains."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf
from scipy import constants
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation
from scipy.special import spherical_jn

from electrolites import aniso, efg_hfc, nmr, nqr
from electrolites.aniso_nuclear_bath import MU_N_MHZ_T

X, Y, Z = np.eye(3)


def test_integer_principal_transitions_and_temperatures():
    gamma, cq, eta = 3.077, -5.52, .27
    nucleus = nqr.Nucleus.principal(1., gamma, cq, eta)
    gaps = abs(cq)*np.array([(3+eta)/4, (3-eta)/4, eta/2])
    for axis, gap in zip([X, Y, Z], gaps, strict=True):
        lines = nucleus.lines(polarization=axis, temperature_k=295.)
        index = lines.strength.argmax()
        assert lines.frequency_mhz[index] == pytest.approx(gap)
        assert lines.strength[index] == pytest.approx(gamma**2)
    powder = nucleus.powder(temperature_k=295.)
    np.testing.assert_allclose(powder.frequency_mhz, gaps[::-1])
    np.testing.assert_allclose(powder.strength, gamma**2/3)
    hot = nucleus.powder(temperature_k=295.e6)
    expected = hot.strength*hot.frequency_mhz*nqr._MHZ_TO_K/(3*295.e6)
    np.testing.assert_allclose(hot.absorption, expected, rtol=1.e-11)
    transformed = nqr.Nucleus.principal(1., gamma, -cq, eta).powder(temperature_k=1.e-7)
    cold = nucleus.powder(temperature_k=1.e-7)
    np.testing.assert_allclose(transformed.frequency_mhz, cold.frequency_mhz)
    assert transformed.absorption[0] < 1.e-20
    assert cold.absorption[1] < 1.e-20
    assert cold.absorption[0] == pytest.approx(gamma**2/3)


@pytest.mark.parametrize('spin', [1., 1.5, 2., 2.5, 3.5])
def test_axial_multiplets(spin):
    gamma, cq = -1.2, 26.
    site = nqr.Nucleus.principal(spin, gamma, cq)
    m = np.arange(spin % 1., spin)
    spacing = 3*cq/(4*spin*(2*spin-1))
    expected = (2*m+1)*spacing
    values = site.powder(temperature_k=2.)
    physical = values.strength > 1.e-14
    np.testing.assert_allclose(values.frequency_mhz[physical], expected)
    np.testing.assert_allclose(values.strength[physical], gamma**2*(spin*(spin+1)-m*(m+1))/3)


def test_half_integer_asymmetry_and_degenerate_gauge(monkeypatch):
    site = nqr.Nucleus.principal(1.5, 4.176, -56., .38)
    lines = site.lines(temperature_k=.1, polarization=[.6, .8, 0.])
    np.testing.assert_allclose(lines.frequency_mhz, 28.*np.sqrt(1.+.38**2/3))
    eig = np.linalg.eigh
    v = np.eye(4, dtype=complex)
    rng = np.random.default_rng(15)
    for i in (0, 2):
        unitary, _ = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))
        v[i:i+2, i:i+2] = unitary
    pulse = site.nutation(lines.frequency_mhz[0], [.001, .002], 100., temperature_k=10.)

    def rotated(h):
        e, u = eig(h)
        if h.ndim == 3 and h.shape[0] == 1:
            return e, u @ v
        return e, u

    monkeypatch.setattr(np.linalg, 'eigh', rotated)
    other = site.lines(temperature_k=.1, polarization=[.6, .8, 0.])
    np.testing.assert_allclose(lines.strength, other.strength)
    np.testing.assert_allclose(lines.absorption, other.absorption)

    def static_rotation(h):
        e, u = eig(h)
        return e, u @ v if h.ndim == 2 else u

    monkeypatch.setattr(np.linalg, 'eigh', static_rotation)
    changed = site.nutation(lines.frequency_mhz[0], [.001, .002], 100., temperature_k=10.)
    np.testing.assert_allclose(changed.amplitude_mhz_t, pulse.amplitude_mhz_t, atol=2.e-17)


def test_circular_polarization_and_shielding():
    sigma = np.array([[21., 16., -13.], [-5., 30., 1.], [2., 3., 11.]])
    site = nqr.Nucleus.principal(1., 3., 4., shielding_ppm=sigma)
    field = [.32, .11, .24]
    s = aniso._spin(1.)
    q = 3*s[2] @ s[2]-2*np.eye(3)
    expected = q-3*np.einsum('a,ab,bij->ij', field, np.eye(3)-1.e-6*sigma, s)
    np.testing.assert_allclose(site.hamiltonian(field), expected)
    for sign in (-1, 1):
        pure = nqr.Nucleus.principal(1., sign*3., 0.)
        for hand in (-1, 1):
            e = (X+hand*1j*Y)/np.sqrt(2)
            p = pure.lines(Z, temperature_k=10., polarization=e)
            w = pure.powder(1., temperature_k=10., polarization=e, order=8)
            strength = 18. if hand == -sign else 0.
            assert sum(p.strength) == pytest.approx(strength, abs=1.e-13)
            assert sum(w.strength) == pytest.approx(strength, abs=1.e-13)


def test_powder_azimuth_with_arbitrary_ellipticity():
    site = nqr.Nucleus.principal(1.5, 4., 5., .28, shielding_ppm=[1., 3., 9.])
    e = np.array([1., .4j, .2+.1j])/1.1
    f = np.linspace(.2, 4., 23)
    p = site.powder(.05, temperature_k=.001, polarization=e, order=5)
    reference = np.zeros_like(f)
    for z, weight in zip(*np.polynomial.legendre.leggauss(5), strict=True):
        for phi in np.arange(10)*np.pi/5:
            for psi in np.arange(4)*np.pi/2:
                r = Rotation.from_euler('ZYZ', [phi, np.arccos(z), psi]).as_matrix()
                one = site.lines(.05*r[:, 2], temperature_k=.001, polarization=r @ e)
                reference += weight/80*one.curve(f, fwhm_mhz=.09)
    np.testing.assert_allclose(p.curve(f, fwhm_mhz=.09), reference, atol=1.e-12)


def test_area_and_coincident_gaps():
    site = nqr.Nucleus.principal(1., 3., 2., 1.)
    p = site.powder(temperature_k=293.)
    np.testing.assert_allclose(p.frequency_mhz, [1., 2.])
    np.testing.assert_allclose(p.strength, [6., 3.])
    f = np.linspace(0., 3., 1001)
    s = p.curve(f, fwhm_mhz=.12, shape='gaussian', power=True)
    assert sum(s)*(f[1]-f[0]) == pytest.approx(p.absorption @ p.frequency_mhz, rel=1.e-10)


def test_powder_nutation_bessel_and_si_signal():
    gamma = 3.077
    site = nqr.Nucleus.principal(1., gamma, 4*3.608/(3-.38), .38)
    alpha = np.array([0., .001, .4, 2.08157598, 5., 8.])
    response = site.nutation(3.608, alpha/(2*np.pi*gamma*300), 300.,
                             temperature_k=293., powder_order=21)
    limit = constants.h*3.608e6/(3*constants.k*293.)
    np.testing.assert_allclose(response.amplitude_mhz_t.imag/gamma,
                               limit*spherical_jn(1, alpha), rtol=2.e-6, atol=1.e-19)
    np.testing.assert_allclose(response.amplitude_mhz_t.real, 0., atol=1.e-19)
    assert response.magnetization(1.89e28)[3].imag == pytest.approx(3.3e-6, rel=.01)
    assert response.nearest_detuning_mhz > 1.
    assert response.max_drive_mhz < .01
    np.testing.assert_allclose(response.signal([0., .25/3.608])[:, 1], response.amplitude_mhz_t.imag)


def test_rf_phase_and_lab_time_integration():
    # Choose an integer carrier cycle count. Integrate the unaveraged RF field.
    site = nqr.Nucleus.principal(1., 3., 4., .2)
    freq, field, temperature = 3.2, .001, .0001
    duration, phase = 128/freq, .57
    pulse = site.nutation(freq, [field], duration, phase_rad=phase, temperature_k=temperature)
    h = site.hamiltonian()
    operator = 3*aniso._spin(1.)[0]
    e, u = np.linalg.eigh(h)
    p = np.exp(-nqr._MHZ_TO_K*e/temperature)
    rho = (u*(p/p.sum())) @ u.conj().T

    def derivative(t, state):
        drive = -field*np.cos(2*np.pi*freq*t+phase) if t <= duration else 0.
        g = -2j*np.pi*(h+drive*operator)
        r = state.reshape(3, 3)
        return (g @ r-r @ g).ravel()

    t = np.linspace(0., 2/freq, 47)
    sol = solve_ivp(derivative, (0., duration+t[-1]), rho.ravel(),
                    t_eval=duration+t, method='DOP853', rtol=1.e-10, atol=1.e-12)
    assert sol.success
    expected = np.einsum('ij,jit->t', operator, sol.y.reshape(3, 3, -1)).real
    np.testing.assert_allclose(pulse.signal(t)[0], expected, atol=5.e-4)


def test_efg_and_orbital_shift():
    mol = gto.M(atom='Cl 0 0 0; H 0 0 1.27455', basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    record = efg_hfc.efg(mf, atoms=[0])[0]
    a = nqr.Nucleus.from_scf(mf, 0, shielding=True)
    np.testing.assert_allclose(a.shielding_ppm, nmr.shielding(mf, atoms=[0])['total'][0], atol=1.e-8)
    assert a.gamma_mhz_t == pytest.approx(MU_N_MHZ_T*.5479162, rel=1.e-5)
    assert a.powder(temperature_k=280.).frequency_mhz[0] == pytest.approx(abs(record['C_Q_MHz'])/2)
    other = SimpleNamespace(Z=17, I=1.5, g_N=.4560824, Q=-.06435)
    b = nqr.Nucleus.from_efg(record, isotope=other)
    np.testing.assert_allclose(b.q_mhz, a.q_mhz*other.Q/record['Q'])
    assert b.gamma_mhz_t == pytest.approx(MU_N_MHZ_T*other.g_N)
    for bad in (SimpleNamespace(Z=9), SimpleNamespace(Z=17, I=1.5, g_N=.456, Q=None)):
        with pytest.raises(ValueError):
            nqr.Nucleus.from_efg(record, isotope=bad)


def test_bad_input():
    with pytest.raises(ValueError):
        nqr.Nucleus.principal(.5, 4., 1.)
    site = nqr.Nucleus.principal(1., 2., 4., .2)
    for kw in ({'polarization': [2., 0., 0.]}, {'order': 1}, {'backend': 'auto'}):
        with pytest.raises(ValueError):
            site.powder(.01, temperature_k=1., **kw)
    with pytest.raises(ValueError, match='resonance'):
        site.nutation(2.1, .2, 1., temperature_k=2.)
    with pytest.raises(ValueError):
        site.nutation(3.2, .2, 1., field_t=X, powder_order=10, temperature_k=2.)
    with pytest.raises(ValueError):
        site.lines(temperature_k=0.)


def test_chlorate_weak_field_and_axis_alignment():
    # Axial spin-3/2: diagonal projection in the two |m|=1/2,3/2 blocks.
    gamma, b = 4.176, .000730
    site = nqr.Nucleus.principal(1.5, gamma, 56.2)
    c = 2/np.sqrt(39.)
    axis = c*Z+np.sqrt(1.-c*c)*X
    p = site.lines(b*axis, temperature_k=295., polarization=Y)
    quartet = p.frequency_mhz[p.frequency_mhz > 28.]
    np.testing.assert_allclose(np.diff(quartet), 3*c*b*gamma, rtol=3.e-8)
    aligned = site.lines(b*Z, temperature_k=295., polarization=X)
    np.testing.assert_allclose(aligned.frequency_mhz[aligned.frequency_mhz > 28.],
                               28.1+np.array([-1., 1.])*gamma*b)


def test_coherent_ladder_and_amplitude_limit():
    # Pure Zeeman: every adjacent state shares a line with its neighbours.
    # In the rotating frame the collective angle is pi*gamma*B1*t.
    gamma = 3.
    site = nqr.Nucleus.principal(2., gamma, 0.)
    t = 100.
    b = np.array([0., .0001, .001, .005, .01])
    temperature = .0004
    pulse = site.nutation(gamma, b, t, temperature_k=temperature, field_t=Z)
    m = np.arange(-2, 3)
    weights = np.exp(m*gamma*nqr._MHZ_TO_K/temperature)
    mz = gamma*(weights @ m)/weights.sum()
    np.testing.assert_allclose(pulse.amplitude_mhz_t.imag, mz*np.sin(np.pi*gamma*b*t), atol=2.e-14)
    line = site.lines(Z, temperature_k=temperature)
    weak = site.nutation(gamma, 1.e-16, t, temperature_k=temperature, field_t=Z)
    np.testing.assert_allclose(weak.amplitude_mhz_t.imag/(2*np.pi*1.e-16*t),
                               line.absorption, rtol=1.e-12)
