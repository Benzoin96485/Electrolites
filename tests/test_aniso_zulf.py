"""Laboratory-frame J spectra, phase, degeneracy, field changes and inputs."""
from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from benchmarks.aniso_zulf import acetonitrile, benzoquinone, ramp
from electrolites import aniso_hyperfine_epr as hf
from electrolites.aniso_radical_pair import Radical
from electrolites.aniso_cidnp import CIDNP
from electrolites.aniso_zulf import ZULF

X, Y, Z = np.eye(3)
H, C = 5.58569468, 1.4048236


@pytest.mark.parametrize('j', [120., -98.])
def test_breit_rabi_and_dephased_singlet(j):
    model = ZULF([.5]*2, [H, C], {(0, 1): j})
    initial = model.singlet(0, 1)
    for field in (0., .25e-6, 3.e-6, 50.e-6):
        d = field*np.diff(model.gamma_hz_t)[0]
        total = field*model.gamma_hz_t.sum()
        gap = np.hypot(j, d)
        e = np.linalg.eigvalsh(model.hamiltonian(field*Z))
        ref = np.sort([j/4+total/2, j/4-total/2, -j/4+gap/2, -j/4-gap/2])
        np.testing.assert_allclose(e, ref, atol=1.e-12)
        p = model.dephase(initial, field*Z)
        # Singlet return P=1-d^2/(2 gap^2) after averaging the beating.
        order = 1.-2./3*(d/gap)**2
        assert model.singlet_order(p, 0, 1) == pytest.approx(order)
        np.testing.assert_allclose(model.dephase(p, field*Z), p, atol=1.e-13)


def test_degenerate_triplet_and_destructive_interference():
    model = ZULF([.5]*2, [1., 1.], {(0, 1): 70.})
    v = np.array([1., 0., 0., -1j])/np.sqrt(2)
    rho = np.outer(v, v.conj())
    np.testing.assert_allclose(model.dephase(rho, 0.*Z), rho, atol=1.e-15)
    assert model.singlet_order(rho, 1, 0) == pytest.approx(-1./3)
    # Identical gamma makes the detector a conserved operator at B = 0.
    p = model.pulse(model.singlet(0, 1), X, .8, sites=[0])
    q = model.spectrum(p, 0.*Z, Z, cutoff=1.e-14)
    assert len(q.frequency_hz) == 0
    # A degenerate pair of lines cancels in the total detector.
    m = ZULF([.5]*2, [1., 1.], {})
    p = np.kron(np.array([[1., 1.], [1., 1.]]), np.array([[1., -1.], [-1., 1.]]))/4
    assert len(m.spectrum(p, 1.e-6*Z, X, cutoff=1.e-14).frequency_hz) == 0
    assert m.spectrum(p, 1.e-6*Z, X, sites=[0]).amplitude[0] == pytest.approx(.5)


def test_signed_moment_and_phase_vs_direct_time_propagation():
    m = ZULF([1., .5, .5], [1., -.45, H], {(0, 1): -2.4, (2, 0): 3., (1, 2): .7})
    rho = m.pulse(m.singlet(1, 2), [1., -2., 1.], .58, sites=[2])
    field = np.array([1., .7, -2.])*1.e-7
    op = m.moment(Y)
    result = m.spectrum(rho, field, Y)
    times = np.linspace(0., .4, 43)
    direct = []
    for t in times:
        u = expm(-2j*np.pi*m.hamiltonian(field)*t)
        direct.append(np.trace(op @ u @ rho @ u.conj().T).real)
    np.testing.assert_allclose(result.trace(times), direct, atol=1.e-13)
    assert result.dc == pytest.approx(np.trace(op @ m.dephase(rho, field)).real)
    assert max(abs(result.amplitude.imag)) > .005
    assert max(abs(result.amplitude.real)) > .005


def test_independent_ode_and_rotation():
    model = ZULF([.5, .5], [H, C], {(0, 1): 10.})
    rho = model.singlet(0, 1)
    a = np.array([.3, .8, -.4])*1.e-6
    b = np.array([-.7, 0., .5])*1.e-6
    dt = .043

    def rhs(t, state):
        h = model.hamiltonian(a+(b-a)*(t/dt))
        r = state.reshape(4, 4)
        return (-2j*np.pi*(h @ r-r @ h)).ravel()

    ref = solve_ivp(rhs, [0., dt], rho.ravel(), atol=1.e-13, rtol=1.e-12)
    assert ref.success
    errors = []
    for steps in [64, 128, 256, 512]:
        q = model.transfer(rho, [a, b], dt, steps=steps, batch_size=27)
        errors.append(np.linalg.norm(q-ref.y[:, -1].reshape(4, 4)))
    np.testing.assert_allclose(np.array(errors[:-1])/errors[1:], 4., rtol=.002)
    assert errors[-1] < 1.e-5
    rot = Rotation.from_rotvec([.5, -.6, .8]).as_matrix()
    other = model.transfer(rho, [rot @ a, rot @ b], dt, steps=512, batch_size=32)
    np.testing.assert_allclose(model.spectrum(q, a, Y).trace([0., .3]),
                               model.spectrum(other, rot @ a, rot @ Y).trace([0., .3]), atol=1.e-11)


def test_ordered_jumps_and_dwells():
    model = benzoquinone(True)
    rho = model.singlet(0, 1)
    fields = np.array([X, X, Z, Z, Y, Y])*1.e-5
    times = [.011, 0., .032, 0., .003]
    state = model.transfer(rho, fields, times, steps=[2, 1, 10, 1, 3])
    for field, t in zip(fields[:-1], times, strict=True):
        u = expm(-2j*np.pi*t*model.hamiltonian(field))
        rho = u @ rho @ u.conj().T
    np.testing.assert_allclose(state, rho, atol=1.e-12)


def test_scalar_spin_multiplets():
    model, rho = acetonitrile()
    q = model.spectrum(rho, np.zeros(3), X, cutoff=1.e-10)
    np.testing.assert_allclose(q.frequency_hz, [1.69, 3.38], atol=1.e-13)
    spin = np.linalg.eigvalsh(model.hamiltonian(np.zeros(3)))
    # Couple N spin 1/2 to the symmetric A3 proton spin space (K=3/2)
    # and two inequivalent copies of K=1/2.
    expected = []
    for j, multiplicity in ((.5, 2), (1.5, 1)):
        for total in (j-.5, j+.5):
            value = -1.69/2*(total*(total+1)-.75-j*(j+1))
            expected.extend([value]*int(multiplicity*(2*total+1)))
    np.testing.assert_allclose(spin, sorted(expected), atol=1.e-13)
    assert len(model.spectrum(rho, 1.e-8*Y, X, cutoff=1.e-10).frequency_hz) == 16


def test_benzoquinone_signed_readout():
    m = benzoquinone()
    z = ramp(m, 1.e-6, 1024, 'cpu')
    earth = ramp(m, 40.e-6, 1024, 'cpu')
    assert z[0] > .48 and abs(z[1]) < .01 and z[2] < -.48
    assert earth[0] > .27 and earth[1] < -.21 and abs(earth[2]) < .07


def test_from_nmr_and_radical_pair_order():
    j = dict(g_factors=[H, 0., C], pairs=[(0, 2)], J_iso={'total': np.array([190.])})
    s = dict(atoms=[0, 2], isotropic=[25., 110.])
    m = ZULF.from_nmr(j, [2, 0], [.5]*2, shielding=s)
    alt = ZULF([.5]*2, [C, H], {(1, 0): 190.}, shielding_ppm=[110., 25.])
    np.testing.assert_allclose(m.hamiltonian(X), alt.hamiltonian(X))
    r = Radical(2., (hf.Nucleus(.5, C, 43.), hf.Nucleus(.5, H, -6.)))
    pair = CIDNP(r, Radical(), coupling_mhz=10.)
    result = pair.evaluate(np.zeros(3), ks_per_us=60., escape_per_us=3., initial_singlet=0.)
    density = result.singlet.density
    # At B=0 a scalar preparation carries spin order and zero net spin.
    np.testing.assert_allclose(result.singlet.spin, 0., atol=1.e-13)
    assert abs(m.singlet_order(density, 0, 1)) > .01
    p = m.transfer(density, [0.*Z, 40.e-6*Z], .1, steps=1024)
    assert np.trace(p) == pytest.approx(result.singlet.probability)
    assert abs(np.trace(m.moment(Z) @ p)) > .02
    with pytest.raises(ValueError):
        ZULF.from_nmr(j, [0, 1, 2], [.5]*3)
    with pytest.raises(ValueError):
        ZULF.from_nmr(j, [0, 2], [.5]*2, shielding=dict(atoms=[0], isotropic=[22.]))


def test_thermal_and_invalid_arguments():
    model = ZULF([.5, .5], [1., -1.], {})
    t = 1.e-3
    from scipy.constants import h, k
    b = .9
    probs = np.exp([b*np.dot(pair, model.gamma_hz_t)*h/(k*t)
                    for pair in product([.5, -.5], repeat=2)])
    np.testing.assert_allclose(model.thermal(b*Z, t), np.diag(probs/probs.sum()))
    for values in (np.eye(2), [[0, 2], [1, 0]], {(0, 1): 1j}, {(0, 0): 1.}):
        with pytest.raises(ValueError):
            ZULF([.5]*2, [1., 1.], values)
    with pytest.raises(ValueError):
        ZULF([.5]*9, [1.]*9, {})
    rho = model.singlet(0, 1)
    for fields, times, steps in (([X, Y], [0.], 0), ([X, Y], [-.1], 2),
                                 ([X, Y], [.3], 1.5), ([X], [.3], 1)):
        with pytest.raises(ValueError):
            model.transfer(rho, fields, times, steps=steps)
    for bad in (np.eye(4), -rho, rho*1j, np.diag([np.inf]*4)):
        with pytest.raises(ValueError):
            model.spectrum(bad, Z, X)
    with pytest.raises(ValueError):
        model.pulse(rho, X, 1., sites=[0, 0])
