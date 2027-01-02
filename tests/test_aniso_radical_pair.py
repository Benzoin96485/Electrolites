"""Quantum and frozen spin-selective radical reaction controls."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from benchmarks.aniso_eseem import ISOTOPES, amidogen
from electrolites import aniso, aniso_hyperfine_epr as hf, aniso_radical_pair as rp
from electrolites.aniso_deer import D_MHZ_NM3
from electrolites.kramers import kramers_tensors

FREE = rp.Radical()
ZERO = [0., 0., 0.]


def test_independent_decay_and_persistent_classes():
    t = np.linspace(0., 3., 51)
    # A symmetric exchange preserves the singlet/triplet decomposition.
    pair = rp.Pair(FREE, FREE, coupling_mhz=[.1, .23, .48])
    for ks, kt in ((2., .5), (0., .5), (2., 0.), (0., 0.)):
        row = pair.evaluate([.001, -.01, .005], ks_per_us=ks, kt_per_us=kt,
                            initial_singlet=.32, times_us=t)
        np.testing.assert_allclose(row.singlet, .32*np.exp(-ks*t), atol=1.e-12)
        np.testing.assert_allclose(row.triplet, .68*np.exp(-kt*t), atol=1.e-12)
        assert row.singlet_yield == pytest.approx(.32 if ks else 0.)
        assert row.triplet_yield == pytest.approx(.68 if kt else 0.)
        assert row.singlet_yield+row.triplet_yield+row.unreacted == pytest.approx(1.)
        if ks*kt:
            assert row.mean_lifetime_us == pytest.approx(.32/ks+.68/kt)
        else:
            assert np.isinf(row.mean_lifetime_us)


def test_degenerate_dark_subspace():
    # The two polarized triplets have identical energy (zero) for opposite
    # g values, yet the zero projection triplet couples to the singlet.
    pair = rp.Pair(rp.Radical(2.), rp.Radical(-2.))
    p = pair.evaluate([0., 0., .0004], ks_per_us=.35, kt_per_us=0., initial_singlet=0.)
    assert p.singlet_yield == pytest.approx(1/3)
    assert p.unreacted == pytest.approx(2/3)
    assert p.triplet_yield == 0.
    q = pair.evaluate([0., 0., .0004], ks_per_us=.35, kt_per_us=0.)
    assert q.mean_lifetime_us == pytest.approx(2/.35)
    assert q.singlet_yield == pytest.approx(1.)
    assert q.unreacted == pytest.approx(0.)


def test_delta_g_and_exceptional_point():
    ks, kt = 3., 1.
    # S,T0 block has off-diagonal -i*Omega and eigenvalue splitting
    # 2*sqrt((ks-kt)^2/16-Omega^2). Evaluate at its defective pole.
    b = (ks-kt)/(4*np.pi*rp.MUB_MHZ_T)
    t = np.linspace(0., 10., 61)
    pair = rp.Pair(rp.Radical(2.), rp.Radical(1.))
    row = pair.evaluate([0., 0., b], ks_per_us=ks, kt_per_us=kt, times_us=t)
    np.testing.assert_allclose(row.singlet, (1-.5*t)**2*np.exp(-2*t), atol=1.e-13)
    np.testing.assert_allclose(row.triplet, (.5*t)**2*np.exp(-2*t), atol=1.e-13)
    assert row.triplet_yield == pytest.approx(1/16)
    assert row.singlet_yield == pytest.approx(15/16)
    # Force the batched path to encounter the same pole.
    zero = rp.Radical(2., (hf.Nucleus(.5, 1., 0.),))
    batch = rp.Pair(zero, rp.Radical(1.), frozen_samples=16)
    other = batch.evaluate([0., 0., b], ks_per_us=ks, kt_per_us=kt, times_us=t)
    assert other.triplet_yield == pytest.approx(row.triplet_yield)
    np.testing.assert_allclose(other.singlet, row.singlet, atol=1.e-13)


def test_single_spin_swap_and_frozen_limit():
    # At zero field isotropic hyperfine exchange with a spin-half nucleus
    # is a partial SWAP. A static classical vector gives a different result.
    a, k = 1.7, .48
    t = np.linspace(0., 4., 91)
    center = rp.Radical(nuclei=[hf.Nucleus(.5, 1.7, a)])
    for samples, amp, freq in [(None, 3/8, a), (128, .5, a*np.sqrt(.75))]:
        pair = rp.Pair(center, FREE, frozen_samples=samples)
        r = pair.evaluate(ZERO, ks_per_us=k, kt_per_us=k, times_us=t)
        omega = 2*np.pi*freq
        np.testing.assert_allclose(r.singlet, np.exp(-k*t)*(1-amp+amp*np.cos(omega*t)), atol=1.e-12)
        np.testing.assert_allclose(r.survival, np.exp(-k*t), atol=1.e-12)
        assert r.mean_lifetime_us == pytest.approx(1/k)
        assert r.triplet_yield == pytest.approx(amp*omega**2/(omega**2+k**2))


def test_unequal_kinetics_against_density_ode():
    # Independent electron and nuclear Pauli products with no Hamiltonian
    # matrices taken from the production solver.
    s = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])/2
    g = np.array([[2.01, .03, -.08], [.14, 2., -.02], [.05, .02, 1.94]])
    a = np.array([[2., .22, -.32], [-.1, 1.9, .27], [.15, .7, -.92]])
    j = np.array([[.7, .3, -.5], [.1, .9, -.17], [.11, .2, 1.1]])
    field = np.array([.13, -.19, .32])*1.e-3
    site = hf.Nucleus(.5, -3., a)
    pair = rp.Pair(FREE, rp.Radical(g, [site]), coupling_mhz=j)
    h = np.zeros((8, 8), complex)
    for i in range(3):
        x = np.kron(s[i], np.eye(4))
        y = np.kron(np.eye(2), np.kron(s[i], np.eye(2)))
        z = np.kron(np.eye(4), s[i])
        h += rp.MUB_MHZ_T*(aniso.GE*field[i]*x+(field @ g)[i]*y)
        h -= rp.MU_N_MHZ_T*site.g_n*field[i]*z
        for lobe in range(3):
            h += j[i, lobe]*x @ np.kron(np.eye(2), np.kron(s[lobe], np.eye(2)))
            h += a[i, lobe]*y @ np.kron(np.eye(4), s[lobe])
    h *= 2*np.pi
    ket = np.array([0., 1., -1., 0.])/np.sqrt(2)
    ps = np.kron(np.outer(ket, ket), np.eye(2))
    pt = np.eye(8)-ps
    ks, kt, f = 3.7, 2.4, .76
    loss = ks*ps+kt*pt
    rho = f*ps/2+(1-f)*pt/6

    def ode(time, state):
        r = state[:-2].reshape(8, 8)
        return np.r_[(-1j*(h @ r-r @ h)-.5*(loss @ r+r @ loss)).ravel(),
                     ks*np.trace(ps @ r), kt*np.trace(pt @ r)]

    grid = np.linspace(0., .42, 15)
    ref = solve_ivp(ode, (0., 14.), np.r_[rho.ravel(), 0., 0.].astype(complex),
                    method='DOP853', rtol=1.e-10, atol=2.e-13, t_eval=np.r_[grid, 14.])
    assert ref.success
    r = pair.evaluate(field, ks_per_us=ks, kt_per_us=kt, initial_singlet=f, times_us=grid)
    expected = np.einsum('ij,jit->t', ps, ref.y[:-2, :-1].reshape(8, 8, -1))
    np.testing.assert_allclose(r.singlet, expected, atol=1.e-10)
    np.testing.assert_allclose([r.singlet_yield, r.triplet_yield], ref.y[-2:, -1], atol=1.e-10)


def test_rotation_and_dipole_distance():
    tensor = np.diag([1.9, 2., 2.3])
    a = np.diag([1., 2., 3.])
    rot = Rotation.from_rotvec([.23, -.7, 1.3]).as_matrix()
    vector = np.array([.5, .2, 1.21])
    field = np.array([.025, -.007, -.004])
    traces = []
    for r in (np.eye(3), rot):
        radical = rp.Radical(r @ tensor @ r.T, (hf.Nucleus(1., .5, r @ a @ r.T),))
        pair = rp.Pair(radical, FREE, separation_nm=r @ vector)
        traces.append(pair.evaluate(r @ field, ks_per_us=.1, kt_per_us=1.).triplet_yield)
    assert traces[0] == pytest.approx(traces[1], abs=1.e-11)
    pair = rp.Pair(FREE, FREE, separation_nm=[0., 0., 2.])
    np.testing.assert_allclose(pair.coupling_mhz, D_MHZ_NM3*np.diag([1., 1., -2.])/8)


def test_joint_pseudospin_gauge():
    tensors = kramers_tensors(amidogen(), atoms=[0], g_factors={0: ISOTOPES[0].g_n})
    rot = Rotation.from_rotvec([-.73, .65, 1.1]).as_matrix()
    spin = tensors.g.parts['spin']
    rotated = SimpleNamespace(
        g=SimpleNamespace(parts={'spin': spin @ rot}, matrix=tensors.g.matrix @ rot),
        hyperfine={0: SimpleNamespace(matrix=tensors.hyperfine[0].matrix @ rot)},
        isotopes=tensors.isotopes)
    x, y = [rp.Radical.from_kramers(t, {0: .5}) for t in (tensors, rotated)]
    np.testing.assert_allclose(x.g, y.g, atol=1.e-12)
    np.testing.assert_allclose(x.nuclei[0].a_mhz, y.nuclei[0].a_mhz, atol=1.e-12)
    assert min(x.spin_weights) > .95
    rotated.g.parts['spin'] *= -1
    with pytest.raises(ValueError, match='proper'):
        rp.Radical.from_kramers(rotated, {0: .5})


def test_invalid_and_zero_rates():
    site = hf.Nucleus(1., .2, .5, [0., 0., 1.])
    atom = rp.Radical(nuclei=[site])
    for options in (dict(max_states=8), dict(frozen_samples=5), dict(frozen_samples=8),
                    dict(separation_nm=ZERO)):
        with pytest.raises(ValueError):
            rp.Pair(atom, FREE, **options)
    pair = rp.Pair(atom, FREE)
    for field, ks, kt, f, t in [(0., 1., 1., 1., []), (ZERO, -1., 1., 1., []),
                                (ZERO, 1., np.nan, 1., []), (ZERO, 1., 1., 1.1, []),
                                (ZERO, 1., 1., 1., [0., -.1])]:
        with pytest.raises(ValueError):
            pair.evaluate(field, ks_per_us=ks, kt_per_us=kt, initial_singlet=f, times_us=t)
    closed = pair.evaluate(ZERO, ks_per_us=0., kt_per_us=0., times_us=[0., .3])
    np.testing.assert_allclose(closed.survival, 1.)
    assert closed.unreacted == 1.


def test_scrambled_sphere_common_samples_and_batched_dynamics():
    # Infinite-ensemble covariance is I(I+1) A A^T / 3. The finite
    # samples must give the same result as averaging each 4-state solve.
    a = np.array([[1., .05, .13], [-.03, .7, .09], [-.2, .07, -.64]])
    site = hf.Nucleus(1., .24, a)
    samples = rp.Pair(rp.Radical(2., [site]), FREE, frozen_samples=8192, seed=41)
    h = samples.frozen_shifts_mhz[:, 0]
    np.testing.assert_allclose(h.T @ h/len(h), (2/3)*a @ a.T, atol=3.e-5)
    short = rp.Pair(rp.Radical(2., [site]), FREE, frozen_samples=32, seed=41)
    np.testing.assert_allclose(short.frozen_shifts_mhz[:, 0], h[:32])
    kw = dict(ks_per_us=.4, kt_per_us=.97, times_us=[0., .12, .45], initial_singlet=.61)
    b = [.0, .0, .005]
    direct = []
    for vector in h[:32]:
        # A field-dependent g tensor below reproduces this static offset.
        g = 2*np.eye(3)
        g[2] += vector/(b[2]*rp.MUB_MHZ_T)
        q = rp.Pair(rp.Radical(g), FREE).evaluate(b, **kw)
        direct.append(np.r_[q.singlet_yield, q.triplet_yield, q.mean_lifetime_us,
                            q.singlet, q.triplet])
    check = short.evaluate(b, **kw)
    np.testing.assert_allclose(np.r_[check.singlet_yield, check.triplet_yield,
                                     check.mean_lifetime_us, check.singlet, check.triplet],
                               np.mean(direct, axis=0), atol=2.e-11, rtol=0.)


def test_low_field_dip_and_high_field_isolation():
    # Lifting degeneracies at low field can increase singlet -> triplet
    # conversion before the two polarized channels separate at high field.
    a, k = 2., .07
    center = rp.Radical(nuclei=(hf.Nucleus(.5, 0., a),))
    pair = rp.Pair(center, FREE)
    def yield_at(relative):
        b = relative*a/(aniso.GE*rp.MUB_MHZ_T)
        return pair.evaluate([0., 0., b], ks_per_us=k, kt_per_us=k).singlet_yield
    assert yield_at(.1) < yield_at(500.) < yield_at(0.)
    limit = .5+.5*k*k/(k*k+(np.pi*a)**2)
    assert yield_at(500.) == pytest.approx(limit, abs=3.e-6)


def test_hybrid_retained_nuclear_spin():
    # Retain one quadrupolar spin. Recreate each independent field draw
    # as a change to the right electron Zeeman tensor for a fixed field.
    first = hf.Nucleus(1., .38, [1.2, 1.45, -.8], [-.1, .03, .07])
    second = hf.Nucleus(.5, 1.2, 2.2)
    a, b = rp.Radical(nuclei=[first]), rp.Radical(nuclei=[second])
    mixed = rp.Pair(a, b, coupling_mhz=.41, frozen_samples=16, quantum_sites=[(0, 0)])
    assert mixed.dimension == 12
    field = [0., .002, 0.]
    kw = dict(ks_per_us=.7, kt_per_us=2.1, initial_singlet=.86, times_us=[.02, .11])
    samples = []
    for vector in mixed.frozen_shifts_mhz[:, 1]:
        g = np.eye(3)*aniso.GE
        g[1] += vector/(field[1]*rp.MUB_MHZ_T)
        result = rp.Pair(a, rp.Radical(g), coupling_mhz=.41).evaluate(field, **kw)
        samples.append(np.r_[result.singlet_yield, result.singlet, result.triplet])
    result = mixed.evaluate(field, **kw)
    np.testing.assert_allclose(np.r_[result.singlet_yield, result.singlet, result.triplet],
                               np.mean(samples, axis=0), atol=1.e-11, rtol=0.)
    for sites in [[(0, 0), (0, 0)], [(0, 0), (1, 3)], [(0, 0), (1, 0)]]:
        with pytest.raises(ValueError):
            rp.Pair(a, b, frozen_samples=4, quantum_sites=sites)


@pytest.mark.parametrize('rates', [(0., 0.), (.7, .7), (1., 9.7), (62., .1)])
def test_sparse_quantum_trace_over_complete_basis(rates):
    a = rp.Radical(1.91, [hf.Nucleus(.5, 1.4, 1.2), hf.Nucleus(.5, -.51, -.51)])
    b = rp.Radical(2., [hf.Nucleus(1., 2.5, -.87)])
    kwargs = dict(ks_per_us=rates[0], kt_per_us=rates[1])
    z, times = -.0003, [0., .02, .14, 1.1, 2., .14]
    dense = rp.Pair(a, b, coupling_mhz=-.69).evaluate([0., 0., z], times_us=times, **kwargs)
    trace = rp.QuantumTrace(a, b, coupling_mhz=-.69, **kwargs)
    rows = [trace.propagate(z, times, nuclear_ket=ket) for ket in np.eye(12)]
    np.testing.assert_allclose(np.vstack([x.singlet for x in rows]).mean(axis=0), dense.singlet,
                               atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(np.vstack([x.triplet for x in rows]).mean(axis=0), dense.triplet,
                               atol=1.e-11, rtol=0.)
    # The random state reproduces the complete trace in expectation.
    samples = trace.propagate(z, times, samples=32, seed=77)
    assert np.max(np.diff(samples.survival[:, :5])) < 1.e-10
    np.testing.assert_allclose(samples.singlet.mean(axis=0), dense.singlet, atol=.05)


def test_sparse_limits():
    trace = rp.QuantumTrace(FREE, FREE, ks_per_us=1., kt_per_us=1.)
    assert trace.propagate(0., .5).singlet.item() == pytest.approx(np.exp(-.5))
    with pytest.raises(ValueError, match='normalized'):
        trace.propagate(0., .5, nuclear_ket=[.95])
    with pytest.raises(ValueError, match='isotropic'):
        rp.QuantumTrace(rp.Radical([2., 2., 2.2]), FREE, ks_per_us=1., kt_per_us=0.)
    with pytest.raises(ValueError, match='max_states'):
        rp.QuantumTrace(FREE, FREE, ks_per_us=1., kt_per_us=0., max_states=3)
