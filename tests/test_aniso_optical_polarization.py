"""Nuclear projection, local channels, full-density and signed field controls."""
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from benchmarks.aniso_optical_polarization import nitrogen14, nitrogen15, field, jacques
from benchmarks.aniso_odmr import Triplet, triplet, hf, Rates, RATES, X, Y, Z
from electrolites.aniso_optical_polarization import Polarizer, Relaxation


def _full_reference(method):
    # Construct all 14 states independently, including optical coherences,
    # using the historical 15N parameters and column-major vectorization.
    s = np.array([[[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]],
                  [[0., -1j, 0.], [1j, 0., -1j], [0., 1j, 0.]],
                  np.sqrt(2)*np.diag([1., 0., -1.])])/np.sqrt(2.)
    n = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])/2.

    def h(d, a):
        field = .00028*s[1]+.0472*s[2]
        return (np.kron(d*s[2] @ s[2]+28025.*field, np.eye(2))
                + a*sum(np.kron(x, y) for x, y in zip(s, n, strict=True)))

    mat = block_diag(h(2870., -3.05), h(-1420., 60.), np.zeros((2, 2)))
    eye = np.eye(14)
    l0 = -2j*np.pi*(np.kron(eye, mat)-np.kron(mat.T, eye))

    def jumps(rate, src, dst, groups):
        for part in groups:
            u = np.zeros_like(mat)
            for k in part:
                u[dst[k], src[k]] = 1.
            w = u.conj().T @ u
            l0[:] += rate*(np.kron(u.conj(), u)-.5*(np.kron(eye, w)+np.kron(w.T, eye)))

    ground = np.arange(6)
    excited = ground+6
    shelf = np.arange(12, 14)
    pair = [[0], [1]] if method == 'populations' else [[0, 1]]
    groups = [np.array(v)+2*i for i in range(3) for v in pair]
    if method == 'coherent':
        groups = [range(6)]
    jumps(4.1, ground, excited, groups)
    jumps(63.2, excited, ground, groups)
    for i in range(3):
        jumps(10.8 if i == 1 else 60.7, excited[2*i:], shelf, pair)
        jumps(.8 if i == 1 else .4, shelf, ground[2*i:], pair)
    vector = np.zeros(196)
    vector[0] = 1.
    l0[0] = eye.ravel()
    density = np.linalg.solve(l0, vector).reshape(14, 14, order='F')
    return density.reshape(7, 2, 7, 2)


@pytest.mark.parametrize('method', ['populations', 'resolved', 'coherent'])
def test_full_lindblad(method):
    model = nitrogen15(historical=True, transfer=method)
    result = model.steady(.0472*Z+.00028*Y, 4.1)
    ref = _full_reference(method)
    expected = np.trace(ref, axis1=0, axis2=2)
    np.testing.assert_allclose(result.ensemble.density[0], expected, atol=2.e-12)
    np.testing.assert_allclose(result.ground_zero.density[0], ref[1, :, 1, :], atol=2.e-12)
    np.testing.assert_allclose(result.ground.density[0],
                               np.trace(ref[:3, :, :3, :], axis1=0, axis2=2), atol=2.e-12)
    assert result.emission_per_us[0] == pytest.approx(
        63.2*np.trace(ref.reshape(14, 14)[6:12, 6:12]).real)
    assert abs(result.ensemble.polarization[0]-result.ground_zero.polarization[0]) > 1.e-4
    assert np.all(result.ensemble.populations >= 0.)


def test_no_optical_relaxation_channels():
    # Dark relaxation of the two independent spins. Check that one reset
    # leaves the reduced density of the spectator unchanged.
    level = triplet(0., nuclei=(hf.Nucleus(.5, 0., 0.),))
    relax = Relaxation.from_times
    model = Polarizer(level, level, RATES,
                      electron=(relax(3., 1.5), Relaxation()),
                      nuclear=(relax(5., 2.), Relaxation()))
    t = np.array([0., .7, 1.1, 3., 23.])
    ket = np.kron([1., 0., 0.], [np.sqrt(.8), np.sqrt(.2)*1j])
    state = model.transient(0.*Z, 0., t, initial=np.outer(ket, ket.conj()))
    np.testing.assert_allclose(state.ensemble.vector[:, 1], .8*np.exp(-t/2.), atol=1.e-12)
    np.testing.assert_allclose(state.ensemble.vector[:, 2], .6*np.exp(-t/5.), atol=1.e-12)
    np.testing.assert_allclose(state.ground_zero.probability, (1.-np.exp(-t/3.))/3., atol=1.e-12)
    assert np.isnan(state.ground_zero.polarization[0])
    np.testing.assert_allclose(state.ground_zero.normalized[1:], state.ensemble.normalized[1:],
                               atol=1.e-12)
    np.testing.assert_allclose(state.emission_per_us, 0., atol=1.e-14)


def test_approach_to_steady_state_and_angular_response():
    model = nitrogen14()
    fields = field([450., 1024., 450., 1024.], [0., 0., .2, .2])
    a = model.steady(fields, 5.)
    p = a.ground_zero.polarization
    assert p[0] > .9 and p[1] > .85 and p[2] > .85 and abs(p[3]) < .03
    np.testing.assert_allclose(a.ground_zero.populations @ [1., 0., -1.], p, atol=1.e-11)
    b = model.steady(-fields, 5.)
    np.testing.assert_allclose(a.ensemble.populations, b.ensemble.populations[:, ::-1], atol=1.e-10)
    np.testing.assert_allclose(a.emission_per_us, b.emission_per_us, atol=1.e-10)
    trace = model.transient(fields[0], 5., [0., 1., 1000.])
    assert abs(trace.ensemble.polarization[0]) < 1.e-12
    assert .01 < trace.ensemble.polarization[1] < p[0]
    np.testing.assert_allclose(trace.ensemble.vector[-1], a.ensemble.vector[0], atol=1.e-8)


def test_joint_rotation():
    rot = Rotation.from_rotvec([.3, -.65, 1.4]).as_matrix()

    def run(r):
        def tensor(a):
            return r @ np.diag(a) @ r.T

        def level(d, h):
            site = hf.Nucleus(1., .4, tensor(h), tensor([.3, .6, -4.2]))
            return Triplet(tensor([.001, -.001, d]), tensor([2., 2.1, 2.01]), (site,))

        relax = Relaxation(.05, .01)
        sample = Polarizer(level(.1, [-2., -2.4, -2.8]), level(.048, [-38., -40., -41.]), RATES,
                           optical_axis=r @ Z, transfer='populations', nuclear=(relax, relax),
                           electron=(relax, relax))
        return sample.steady(r @ (.05*Z+.00095*X), [3., 12.])

    a, b = run(np.eye(3)), run(rot)
    np.testing.assert_allclose(a.ground_zero.vector @ rot.T, b.ground_zero.vector, atol=1.e-10)
    np.testing.assert_allclose(a.ensemble.populations, b.ensemble.populations, atol=1.e-10)


def test_jacques_independent_two_state_projection():
    b = np.array([0., 20., 200., 440., 510., 610., 790.])

    def avg(x):
        h = np.array([[0., 60./np.sqrt(2.)], [60./np.sqrt(2.), -1450.+2.8025*x]])
        _, v = np.linalg.eigh(h)
        return ((v[0]*v[1])**2).sum()

    a = np.array([avg(x) for x in b])
    r = np.array([avg(-x) for x in b])
    np.testing.assert_allclose((a-r)/(a+r+.018), jacques(b))
    assert .75 < jacques(440.) < .81
    assert nitrogen15(historical=True).steady(.05*Z, 5.).ground_zero.polarization[0] < -.7
    assert nitrogen15().steady(.05*Z, 5.).ground_zero.polarization[0] > .7


def test_invalid_and_disconnected():
    level = triplet(nuclei=(hf.Nucleus(.5, 1., [0., 0., 2.]),))
    for bad in [dict(transfer='unknown'), dict(electron=()), dict(nuclear=(Relaxation(),))]:
        with pytest.raises(ValueError):
            Polarizer(level, level, Rates(1., 1., 1., .2, .1), **bad)
    with pytest.raises(ValueError):
        Polarizer(triplet(), triplet(), RATES)
    with pytest.raises(ValueError):
        Relaxation.from_times(1., 2.)
    m = Polarizer(level, level, RATES)
    with pytest.raises(ValueError, match='disconnected'):
        m.steady(.001*Z, 2.)
    for b, rate in [(Z, -1.), (np.ones(2), 1.), (np.zeros((2, 3)), [1., 2., 3.])]:
        with pytest.raises(ValueError):
            m.steady(b, rate)
    for bad in [dict(batch_size=0), dict(backend='none')]:
        with pytest.raises(ValueError):
            m.steady(X, 1., **bad)
    with pytest.raises(ValueError):
        m.transient(Z, 1., -.1)
    with pytest.raises(ValueError):
        m.transient(Z, 1., .1, initial=np.eye(2))
