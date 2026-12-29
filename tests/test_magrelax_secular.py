"""Independent Lindblad dynamics and arbitrary unitary gauges of doublets."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import block_diag, expm

from electrolites import aniso
from electrolites.magrelax import RamanGrid, SpinPhononModel

GOLDEN = 4*np.pi**2*29979245800.


def random_model(e, seed=162):
    rng = np.random.default_rng(seed)
    n = len(e)
    a = rng.normal(size=(6, n, n)) + 1j*rng.normal(size=(6, n, n))
    a += a.conj().transpose(0, 2, 1).copy()
    return SpinPhononModel(e, [8., 15., 28.], .07*a[:3], a[3:])


def test_two_level_coherence():
    s = aniso._spin(.5)
    model = SpinPhononModel([0, 0], [15.], s[:1]*.01, aniso.GE*s)
    b = [0., 0., 1.]
    r = model.rates(15, field=b)
    q = model.secular(15, field=b)
    assert_allclose(q.diagonal_block, r.total.generator)
    assert_allclose(q.magnetic_correlation().integral_time, r.gap_time)
    assert len(q.sectors) == 3
    for block in q.sectors:
        if block.frequency_cm:
            assert_allclose(block.decay_rates, [r.gap_rate/2])
    time = np.array([0, 1e-13, 3e-9, r.gap_time])
    w = 2*np.pi*29979245800.*q.energies_cm[1]
    assert_allclose(q.symmetrized(s[0], time), .25*np.cos(w*time)*np.exp(-.5*r.gap_rate*time))
    rho = np.array([[.5, -.5j], [.5j, .5]])
    assert_allclose(q.derivative(rho)[0, 1], (-r.gap_rate/2 + 1j*w)*rho[0, 1])


def test_independent_one_phonon_lindblad_and_precession():
    e = np.array([0., 0., 9., 18.])
    # The 9/cm and 18/cm jumps couple several degenerate transitions.
    model = random_model(e)
    q = model.secular(12., fwhm=4.)
    rho = np.outer([1, 2j, 3, -1j], [1, -2j, 3, 1j]) / 15

    def dissipate(j):
        k = j.conj().T @ j
        return j @ rho @ j.conj().T - .5*(k @ rho + rho @ k)

    expected = np.zeros_like(rho)
    for mode, v in zip(model.frequency_cm, model.coupling_cm):
        for gap in (9., 18.):
            mask = e[None, :]-e[:, None] == gap
            jump = v*mask
            weight = GOLDEN*2/np.pi/((mode-gap)**2+4)
            n = 1/np.expm1(gap/(12*aniso.KB_CM))
            expected += weight*((1+n)*dissipate(jump) + n*dissipate(jump.conj().T))
    assert_allclose(expected, q.derivative(rho, interaction_picture=True), rtol=3e-14)
    assert len(q.slow_sector.row) == 6
    assert sum(len(x.row) for x in q.sectors) == 16
    assert_allclose(q.diagonal_block, model.rates(12, fwhm=4).total.generator)


@pytest.mark.parametrize("grid", [None, RamanGrid(.7, 62., 66)])
def test_rotated_doublets(grid):
    e = [0, 0, 13, 13]
    model = random_model(e)
    rng = np.random.default_rng(612)

    def unitary():
        return np.linalg.qr(rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)))[0]

    u = block_diag(unitary(), unitary())

    def rotate(a):
        return u.conj().T @ a @ u

    other = SpinPhononModel(e, model.frequency_cm, rotate(model.coupling_cm), rotate(model.moment))
    a, b = [m.secular(18., raman=grid) for m in (model, other)]
    pa, pb = [m.rates(18., raman=grid) for m in (model, other)]
    # The invariant calculation is necessary here.
    assert abs(pa.gap_rate/pb.gap_rate - 1) > .01
    assert_allclose(a.diagonal_block, pa.total.generator, rtol=1e-12, atol=2e-6)
    assert_allclose(b.diagonal_block, pb.total.generator, rtol=1e-12, atol=2e-6)
    v = rng.normal(size=4) + 1j*rng.normal(size=4)
    rho = np.outer(v, v.conj()) / (v.conj()@v)
    d = a.derivative(rho, interaction_picture=True)
    assert_allclose(rotate(d), b.derivative(rotate(rho), interaction_picture=True), rtol=2e-13)
    assert_allclose(d, d.conj().T, atol=1e-5)
    assert abs(np.trace(d)) < 1e-14*np.linalg.norm(d)
    assert np.max(abs(a.derivative(np.diag(a.equilibrium)))) < 1e-14*np.linalg.norm(d)
    op = model.moment[2]
    time = [0., 1e-12, 2e-9, 1e-8]
    assert_allclose(a.symmetrized(op, time), b.symmetrized(rotate(op), time), atol=3e-13)
    ca = a.magnetic_correlation([0, 0, 1])
    cb = b.magnetic_correlation([0, 0, 1])
    assert_allclose(ca.integral_time, cb.integral_time)
    assert_allclose(ca.at(time), cb.at(time), atol=1e-14)
    assert ca.plateau == 0
    # An independent density-matrix exponential for the block-diagonal noise.
    p = a.equilibrium
    x = op * np.equal.outer(e, e) - np.eye(4)*(op.diagonal() @ p)
    for s in time:
        prop = expm(a.dissipator.reshape(16,16)*s)
        evolved = (prop @ (x*p).ravel()).reshape(4, 4)
        assert_allclose(np.vdot(x, evolved), ca.at(s), atol=1e-14)
        assert np.linalg.eigvalsh((prop @ rho.ravel()).reshape(4, 4)).min() > -1e-12


def test_zero_gap_two_phonon_and_dark_coherence():
    # With Vx and Vy the two opposite denominators leave a commutator
    # proportional to Sz. Dephasing survives even with zero flip rates.
    s = aniso._spin(.5)
    model = SpinPhononModel([0, 0], [8., 17.], .02*s[:2], s)
    grid = RamanGrid(.5, 60, 70)
    q = model.secular(10, raman=grid)
    assert_allclose(q.diagonal_block, 0, atol=1e-13)
    assert_allclose(q.correlation(s[2]).plateau, .25)
    assert q.correlation(s[0]).plateau == 0
    assert np.isfinite(q.correlation(s[0]).integral_time)
    # Rotate Sz to Sx. Now the same dephasing is a population rate.
    flip = SpinPhononModel([0, 0], [8., 17.], .02*s[1:3])
    r = flip.rates(10, raman=grid)
    assert_allclose(q.correlation(s[0]).integral_time, r.gap_time, rtol=1e-13)


def test_roundoff_clusters_and_guards():
    m = random_model([0., 1e-10, 25., 25.])
    assert len(m.secular(14).slow_sector.row) == 8
    assert len(m.secular(14, degenerate_cm=0).slow_sector.row) == 6
    with pytest.raises(MemoryError):
        m.secular(14, memory_mb=.001)
    with pytest.raises(ValueError):
        m.secular(20., raman=RamanGrid(1., 300., 150, scheme="orca"))
    with pytest.raises(ValueError):
        m.secular(20).magnetic_correlation()
    with pytest.raises(ValueError):
        m.secular(20).derivative(np.eye(2))
    with pytest.raises(ValueError):
        m.secular(20).symmetrized(m.moment[0], -1)


def test_cache_roundtrip(tmp_path):
    m = random_model([0., 2., 5.])
    for op in [None, m.moment]:
        model = SpinPhononModel(m.energies_cm, m.frequency_cm, m.coupling_cm, op)
        path = tmp_path / "modes.npz"
        model.save_npz(path)
        other = SpinPhononModel.load_npz(path)
        for name in ("energies_cm", "frequency_cm", "coupling_cm", "moment", "moment_derivative"):
            assert np.array_equal(getattr(model, name), getattr(other, name))

@pytest.mark.parametrize("barrier", [50., 250., 700.])
def test_secular_activated_triplet(barrier):
    # No direct 1 -> 0 process. The excited level mediates escape from
    # both wells. A dense symmetric eigensolve cannot distinguish the
    # slow rate from zero on the scale of the downhill decay.
    t = 1./aniso.KB_CM
    v = np.array([[0., 0., .002], [0., 0., .003], [.002, .003, 0.]])
    m = SpinPhononModel([0., 1., barrier], [barrier], [v])
    p = m.rates(t).total
    q = m.secular(t)
    down = q.diagonal_block[:2, 2]
    expected = down[0]*down[1]/sum(down)*(np.exp(-barrier) + np.exp(1.-barrier))
    s = q.slow_sector
    assert s.decay_rates[0] == 0.
    assert_allclose(s.decay_rates[1], expected, rtol=1e-12, atol=0.)
    assert_allclose(s.decay_rates[1:], p.rates, rtol=1e-12, atol=0.)
    a = np.array([1., -1., .1])
    c = q.correlation(np.diag(a))
    assert c.plateau == 0
    assert_allclose(c.integral_time, p.correlation(a).integral_time, rtol=1e-12)
    assert_allclose(c.at(c.integral_time), c.variance/np.e, rtol=1e-12)
    assert_allclose(q.symmetrized(np.diag(a), c.integral_time),
                    c.variance/np.e, rtol=1e-12)


def test_strict_gaps_and_disconnected_populations():
    # Resolve the small nonzero frequency when degeneracy averaging is
    # explicitly disabled, even in the presence of a much larger gap.
    e = [0., 1e-14, 100.]
    v = np.zeros((1, 3, 3))
    for z in (0., .003):
        v[0, 0, 2] = v[0, 2, 0] = z
        m = SpinPhononModel(e, [80.], v)
        q = m.secular(300., degenerate_cm=0.)
        s = q.slow_sector
        assert len(s.row) == 3
        assert np.count_nonzero(s.decay_rates) == int(z > 0)
        assert_allclose(s.vectors.conj().T @ s.vectors, np.eye(3), atol=1e-14)
        a = np.array([1., -1., 0.])
        c = q.correlation(np.diag(a))
        p = m.rates(300.).total.correlation(a)
        assert_allclose([c.plateau, c.variance], [p.plateau, p.variance])
        assert np.isinf(c.integral_time)
