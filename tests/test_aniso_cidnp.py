"""Independent spin sorting, time propagation and full diffusion equations."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from electrolites import aniso_cidnp as ci, aniso_hyperfine_epr as hf
from electrolites.aniso_endor import MUB_MHZ_T
from electrolites.aniso_radical_pair import Pair, Radical

SPIN = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])/2
X, Y, Z = np.eye(3)
PS = np.outer([0, 1, -1, 0], [0, 1, -1, 0])/2.
PT = np.eye(4)-PS
IDENT = np.eye(8)
S, T, NUC = np.array([[np.kron(np.kron(s, np.eye(2)), np.eye(2)) for s in SPIN],
                    [np.kron(np.kron(np.eye(2), s), np.eye(2)) for s in SPIN],
                    [np.kron(np.eye(4), s) for s in SPIN]])


@pytest.mark.parametrize('precursor', [0., 1.])
@pytest.mark.parametrize('dg,a', [(.00015, 2.), (-.00015, 2.), (-.00015, -2.), (.00015, -2.)])
def test_secular_two_state_and_kaptein_sign(precursor, dg, a):
    # With I_z conserved, the only mixing is S <-> T0 at each m.
    ks, ke, b, j = 10., 2., 1.2, -1.
    left = Radical(2.+dg, (hf.Nucleus(.5, 5.586, a*np.outer(Z, Z)),))
    model = ci.CIDNP(left, Radical(2.), coupling_mhz=j)
    q = model.evaluate(b*Z, ks_per_us=ks, escape_per_us=ke, initial_singlet=precursor)
    expected = []
    for m in (.5, -.5):
        v = np.pi*(dg*MUB_MHZ_T*b+m*a)
        decay = ks/2.+ke
        w = 2*v*v*decay/(decay**2+(2*np.pi*j)**2)
        system = [[ks+ke+w, -w], [-w, ke+w]]
        s, _ = np.linalg.solve(system, [precursor, (1-precursor)/3])
        expected.append(ks*s/2)
    np.testing.assert_allclose(q.singlet.density, np.diag(expected), atol=2.e-12)
    np.testing.assert_allclose(q.singlet.density+q.escape.density, np.eye(2)/2, atol=2.e-11)
    signal = q.singlet.spin[0, 2]
    assert np.sign(signal) == (1.-2.*precursor)*np.sign(dg*a)
    assert q.escape.spin[0, 2] == pytest.approx(-signal, abs=2.e-11)
    assert q.singlet.polarization[0, 2] == pytest.approx(signal/sum(expected))
    assert q.unreacted == 0.


def test_resolved_dark_space_and_conditioning():
    # One of the two nuclear states cancels Delta g. T+ and T- are always dark.
    a = .002*MUB_MHZ_T
    model = ci.CIDNP(Radical(2.001, (hf.Nucleus(.5, 1., [0., 0., a]),)), Radical(2.))
    for p in (.1, .5, 1.):
        r = model.evaluate(Z, ks_per_us=4., nuclear_density=np.diag([p, 1.-p]), initial_singlet=0.)
        assert r.unreacted == pytest.approx(1.-p/3)
        assert r.singlet.probability == pytest.approx(p/3)
        assert r.singlet.polarization[0, 2] == pytest.approx(1.)
        with pytest.raises(ValueError):
            _ = r.triplet.polarization
    r = model.evaluate(Z, ks_per_us=0.)
    assert r.unreacted == 1.
    assert r.singlet.probability == 0.
    r = model.evaluate(Z, ks_per_us=0., kt_per_us=1.)
    assert r.triplet.probability == pytest.approx(.5)
    assert r.unreacted == pytest.approx(.5)


def test_anisotropic_time_domain():
    a = np.array([[.2, -.6, .3], [.7, .5, .4], [.2, -.3, .3]])
    left = Radical(2.1, (hf.Nucleus(.5, 0., a),))
    right = Radical(2.)
    b = 1.e-5*Y
    h = MUB_MHZ_T*b[1]*(2.1*S[1]+2.*T[1])+np.einsum('ij,ikl,jlm->km', a, S, NUC)
    nuclear = .5*np.eye(2)+.3*SPIN[0]-.5*SPIN[1]
    model = ci.CIDNP(left, right)
    f, ks, kt, ke = .4, 1.6, .8, .4
    r = model.evaluate(b, ks_per_us=ks, kt_per_us=kt, escape_per_us=ke, initial_singlet=f,
                       nuclear_density=nuclear)
    ps = np.kron(PS, np.eye(2))
    pt = IDENT-ps
    loss = ks*ps+kt*pt+ke*IDENT

    def rates(t, state):
        rho = state[:64].reshape(8, 8)
        start = -2j*np.pi*(h @ rho-rho @ h)-.5*(loss @ rho+rho @ loss)
        matrices = [ks*ps @ rho @ ps, kt*pt @ rho @ pt, ke*rho]
        flux = [np.trace(x.reshape(4, 2, 4, 2), axis1=0, axis2=2) for x in matrices]
        return np.r_[start.ravel(), np.ravel(flux)]

    rho = np.kron(f*PS+(1.-f)*PT/3, nuclear)
    q = solve_ivp(rates, [0., 23.], np.r_[rho.ravel(), np.zeros(12)], rtol=1.e-10, atol=1.e-12)
    assert q.success
    for i, p in enumerate((r.singlet, r.triplet, r.escape)):
        np.testing.assert_allclose(p.density, q.y[64:, -1].reshape(3, 2, 2)[i], atol=3.e-11)


def test_rotation_nuclear_exchange_and_total():
    field = np.array([.0001, .0007, -.0005])
    j = np.array([[.2, -.1, .7], [0., .3, .3], [.1, 0., .4]])
    rot = Rotation.from_rotvec([.7, -.5, -.4]).as_matrix()

    def compute(r, pairs):
        left = Radical(2.002, (hf.Nucleus(1., 1., 5., r @ np.diag([0., 1., 2.]) @ r.T),))
        m = Radical(2.03, (hf.Nucleus(.5, -3., r @ j @ r.T),))
        options = dict(separation_nm=r @ [1., -.5, 1.], coupling_mhz=-3.)
        model = ci.CIDNP(left, m, **options, nuclear_pairs=pairs)
        q = model.evaluate(r @ field, ks_per_us=2., kt_per_us=.7, escape_per_us=.2)
        if not pairs:
            p = Pair(left, m, **options).evaluate(r @ field, ks_per_us=2.2, kt_per_us=.9)
            assert q.singlet.probability == pytest.approx(p.singlet_yield*2/2.2)
            assert q.triplet.probability == pytest.approx(p.triplet_yield*.7/.9)
        return q

    a = compute(np.eye(3), [(0, 1, j)])
    b = compute(rot, [(1, 0, rot @ j.T @ rot.T)])
    for x, y in zip((a.singlet, a.triplet, a.escape), (b.singlet, b.triplet, b.escape), strict=True):
        assert x.probability == pytest.approx(y.probability)
        np.testing.assert_allclose(x.spin @ rot.T, y.spin, atol=1.e-12)
    c = compute(np.eye(3), [])
    assert abs(a.singlet.probability-c.singlet.probability) > 1.e-5


def test_one_cell_and_isolated_contact():
    g, a, j = (2.01, 2.02), -.47, -.31
    model = ci.CIDNP(Radical(g[0], (hf.Nucleus(.5, 0., a),)), Radical(g[1]), coupling_mhz=j)
    f = [0., -.0003, .0003]
    ref = [model.evaluate(b*Z, ks_per_us=3., escape_per_us=.3, initial_singlet=0.) for b in f]
    for r in ([1.], [2., 1.]):
        step = ci.FlexibleBiradical(r, [j]*len(r), 0., g=g, hyperfine_mhz=a, nuclear_mhz_t=0.,
                                    contact_per_us=3., escape_per_us=.3)
        q = step.profile(f)
        np.testing.assert_allclose(q.spin, [x.singlet.spin[0, 2] for x in ref], atol=1.e-13)
        np.testing.assert_allclose(q.polarization, [x.singlet.polarization[0, 2] for x in ref],
                                   atol=1.e-13)
        np.testing.assert_allclose(q.escape_yield, [x.escape.probability for x in ref], atol=1.e-13)
        assert q.spin[1] == pytest.approx(-q.spin[2])


def _rotational_noise(e, op, scale, tau):
    # Build all 64 density components in the product basis. Filter the
    # fluctuating operators by directly diagonalizing the noise reference H.
    w, v = np.linalg.eigh(e)
    q = v.conj().T @ op @ v
    q *= scale*tau/(1+(2*np.pi*tau*(w[:, None]-w))**2)
    q = v @ q @ v.conj().T
    return ((np.kron(op, IDENT)-np.kron(IDENT, op.T))
            @ (np.kron(q, IDENT)-np.kron(IDENT, q.conj())))


def _dense(r, j, field, g, d):
    # Quasi-static spectators treated elsewhere. Here average the point
    # dipole operator over a sphere instead of using five tensor operators.
    h = MUB_MHZ_T*field*(g[0]*S[2]+g[1]*T[2])+.67*field*NUC[2]+.43*np.sum(S @ NUC, axis=0)
    mean = MUB_MHZ_T*field*np.mean(g)*(S[2]+T[2])
    ss = np.sum(S @ T, axis=0)
    loss = np.kron(PS, np.eye(2))
    dip = 0.
    for z, w in zip(*np.polynomial.legendre.leggauss(4), strict=True):
        for angle in np.arange(8)*np.pi/4:
            axis = [np.sqrt(1-z*z)*np.cos(angle), np.sqrt(1-z*z)*np.sin(angle), z]
            op = ss-3*np.einsum('a,aij,b,bjk->ik', axis, S, axis, T)
            dip += w/16*_rotational_noise(mean, op, (2*np.pi*.38)**2, .037)
    lhs = np.eye(64*len(r), dtype=complex)*.15
    for i, (rad, exchange) in enumerate(zip(r, j, strict=True)):
        view = slice(i*64, i*64+64)
        hh = h+exchange*ss
        mat = 2j*np.pi*(np.kron(hh, IDENT)-np.kron(IDENT, hh.T))+dip/rad**6
        for op in (*S, *T):
            mat += _rotational_noise(mean+exchange*ss, op, 2*1.2, .041)
        if i == len(r)-1:
            mat += .8/2*(np.kron(IDENT, loss.T)+np.kron(loss, IDENT))
        lhs[view, view] += mat
        if i:
            prev = slice(i*64-64, i*64)
            jump = np.eye(64)*d/(r[i]-r[i-1])**2
            lhs[view, view] += jump
            lhs[prev, prev] += jump
            lhs[prev, view] -= jump
            lhs[view, prev] -= jump
    rhs = np.zeros(len(lhs))
    rhs[-64:] = (IDENT-loss).ravel()/6
    rho = np.linalg.solve(lhs, rhs).reshape(-1, 8, 8)
    population = .8*loss @ rho[-1]
    return np.array([population.trace(), 2*np.trace(NUC[2] @ population),
                     .15*np.trace(rho.sum(axis=0))]).real


def test_unreduced_diffusion_orientation_average():
    r, j, g, d = [1.8, 1.3, 1.], [0., -1.5, 3.], [2.1, 1.95], .4
    field = [-.00017, 0., .00017]
    s = ci.FlexibleBiradical(r, j, d, g=g, hyperfine_mhz=.43, nuclear_mhz_t=-.67,
                             contact_per_us=.8, escape_per_us=.15, local_tau_us=.041,
                             variance_per_us2=1.2, rotation_tau_us=.037, dipole_mhz_nm3=.38)
    p = s.profile(field, batch_size=2)
    ref = [_dense(r, j, b, g, d) for b in field]
    np.testing.assert_allclose(np.c_[p.singlet_yield, p.spin, p.escape_yield], ref,
                               rtol=1.e-11, atol=1.e-13)
    assert p.spin[1] == pytest.approx(0., abs=1.e-14)
    assert p.spin[0] == pytest.approx(-p.spin[2])
    assert abs(p.spin[0]) > .0001


def test_spectator_enumeration_and_symmetry():
    opts = dict(g=[2.1, 2.2], hyperfine_mhz=-.5, nuclear_mhz_t=0., contact_per_us=.9,
                escape_per_us=.13)
    fields = [.0002, -.0002]
    for side in (0, 1):
        q = ci.FlexibleBiradical([1.], [-.2], 0., spectator_count=3, spectator_side=side,
                                 spectator_mhz=.25, **opts).profile(fields, batch_size=3)
        spectator = hf.Nucleus(.5, 0., [0., 0., .25])
        a = Radical(2.1, (hf.Nucleus(.5, 0., -.5),)+(spectator,)*(3 if side == 0 else 0))
        b = Radical(2.2, (spectator,)*(3 if side == 1 else 0))
        c = ci.CIDNP(a, b, coupling_mhz=-.2)
        p = c.evaluate(fields[0]*Z, ks_per_us=.9, escape_per_us=.13, initial_singlet=0.)
        assert q.singlet_yield[0] == pytest.approx(p.singlet.probability)
        assert q.spin[0] == pytest.approx(p.singlet.spin[0, 2])
        assert q.spin[1] == pytest.approx(-q.spin[0])


def test_failures_and_empty_product():
    a = Radical(2., (hf.Nucleus(.5, 0., 0.),))
    with pytest.raises(ValueError):
        ci.CIDNP(Radical(), Radical())
    with pytest.raises(ValueError):
        ci.CIDNP(a, a, nuclear_pairs=[(0, 1, 1.), (1, 0, 2.)])
    model = ci.CIDNP(a, a)
    for opts in (dict(kt_per_us=-.1), dict(initial_singlet=1.1), dict(escape_per_us=1j),
                 dict(nuclear_density=np.eye(2)/2), dict(nuclear_density=np.diag([2, -1, 0, 0]))):
        with pytest.raises(ValueError):
            model.evaluate(Z, ks_per_us=1., **opts)
    options = dict(g=[2., 2.], hyperfine_mhz=0., nuclear_mhz_t=0.,
                   escape_per_us=1., contact_per_us=1.)
    for r in ([1., 1.], [0.], [1., 2.], [1j]):
        with pytest.raises(ValueError):
            ci.FlexibleBiradical(r, np.zeros(len(r)), 1., **options)
    s = ci.FlexibleBiradical([1.], [0.], 1., **options)
    with pytest.raises(ValueError):
        _ = s.profile(.0005).polarization
    with pytest.raises(ValueError):
        s.profile([[.1]])
    with pytest.raises(ValueError):
        s.profile(0., batch_size=0)
