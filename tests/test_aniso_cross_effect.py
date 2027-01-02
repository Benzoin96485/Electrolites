"""Independent CE matching, dissipative evolution, factorization and rotations."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from benchmarks.aniso_cross_effect import karabanov, model
from electrolites import aniso_cross_effect as ce, aniso_dnp as dnp, aniso_hyperfine_epr as hf
from electrolites.aniso_endor import MUB_MHZ_T
from electrolites.aniso_nuclear_bath import MU_N_MHZ_T
from electrolites.aniso_radical_pair import Radical

X, Y, Z = np.eye(3)
BATHS = [dnp.Bath(6., 2.), dnp.Bath(12., 1.), dnp.Bath(200., 18.)]


@pytest.mark.parametrize('n,a,d', [(8., .8, .7), (-5., -.7, -1.), (5., 0., 1.), (5., .4, 0.),
                                   (5., .3, 6.), (145., .1, -.5)])
def test_exact_middle_levels_and_minimum(n, a, d):
    separation, gap = ce.matching(n, d, a)
    for offset in (-.12, 0., .32):
        delta = separation+offset
        s = model(1.e5, 1.e5+delta, n, a, BATHS, coupling_mhz=[d, d, -.45])
        middle = s.energies_mhz[2:6]
        centered = middle-middle.mean()
        q2 = n*n+a*a/4
        half2 = q2+delta**2+d**2
        splitting = 2*np.sqrt(n*n*d*d+delta*delta*q2)
        levels = .5*np.sqrt([half2+splitting, max(0., half2-splitting)])
        np.testing.assert_allclose(centered, np.r_[-levels, levels[::-1]], atol=1.e-7)
        assert s.inner_gap_mhz >= gap-1.e-8
        if offset == 0.:
            assert s.inner_gap_mhz == pytest.approx(gap, abs=2.e-9)


def _column_solver(f, drive, p):
    """Column-vectorized 64 equations in a fixed, bare product basis."""
    spin = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])/2
    x, y, z = np.kron(spin, np.eye(4))
    u, v, w = np.kron(np.kron(np.eye(2), spin), np.eye(2))
    a, b, c = np.kron(np.eye(4), spin)
    h = (300.-f)*z+(307.93-f)*w-8*c+drive*(x+u)
    h += .27*(x @ u+y @ v)+.35*(x @ v-y @ u)+.51*z @ w
    h += z @ (.36*a-.44*b+.2*c)+w @ (.05*a+.12*b)
    identity = np.eye(8)
    lio = -2j*np.pi*(np.kron(identity, h)-np.kron(h.T, identity))
    for ops, bath, value in zip(((x, y, z), (u, v, w), (a, b, c)), BATHS, p, strict=True):
        sx, sy, sz = ops
        for op in [np.sqrt((1+value)/(2*bath.t1_us))*(sx+1j*sy),
                   np.sqrt((1-value)/(2*bath.t1_us))*(sx-1j*sy),
                   np.sqrt(2./bath.t2_us-1./bath.t1_us)*sz]:
            loss = op.conj().T @ op
            lio += np.kron(op.conj(), op)-.5*(np.kron(identity, loss)+np.kron(loss.T, identity))
    mat = np.vstack([lio, identity.ravel()])
    steady = np.linalg.lstsq(mat, np.r_[np.zeros(64), 1.], rcond=None)[0]
    obs = 2*np.stack([z, w, c]).reshape(3, 64)
    return lio, steady, obs


def test_full_complex_local_solver_and_off_state():
    p = [-.11, -.12, .003]
    left = Radical(300./MUB_MHZ_T, (hf.Nucleus(.5, 8./MU_N_MHZ_T, np.outer(Z, [.36, -.44, .2])),))
    right = Radical(np.array([300., 300., 307.93])/MUB_MHZ_T)
    j = np.array([[.27, .35, 0.], [-.35, .27, 0.], [0., 0., .51]])
    s = ce.CrossEffect(left, right, Z, 1., BATHS, targets=p, coupling_mhz=j,
                       remote_mhz=np.outer(Z, [.05, .12, 0.]))
    sig = s.steady([300., 308.], .07/300.)
    _, off, obs = _column_solver(300., 0., p)
    np.testing.assert_allclose(sig.off, (obs @ off).real, atol=1.e-10)
    assert abs(sig.off[2]-p[-1]) > 1.e-5
    for i, f in enumerate([300., 308.]):
        gen, reference, _ = _column_solver(f, .07, p)
        np.testing.assert_allclose(np.r_[sig.electrons[i], sig.nuclear[i]],
                                   (obs @ reference).real, atol=1.e-11)
        times = [0., .35, 1.2, 100.]
        evo = s.buildup(f, .07/300., times)
        z = [obs @ expm(gen*t) @ off for t in times]
        np.testing.assert_allclose(np.c_[evo.electrons, evo.nuclear], np.real(z), atol=1.e-10)


def test_global_reduces_to_single_solid_effect():
    left = Radical(300./MUB_MHZ_T, (hf.Nucleus(.5, 8./MU_N_MHZ_T, np.outer(Z, [.5, .3, .15])),))
    right = Radical(308./MUB_MHZ_T)
    s = ce.CrossEffect(left, right, Z, .004, BATHS, relaxation='eigenstate')
    single = dnp.SolidEffect(left, Z, .004, BATHS[0], [BATHS[2]])
    f = np.array([292., 300., 307.94, 308., 312.])
    a = s.steady(f, .0004)
    b = single.steady(f, .0004)
    np.testing.assert_allclose(a.electrons[:, 0], b.electron, atol=5.e-11)
    np.testing.assert_allclose(a.nuclear, b.nuclear[:, 0], atol=5.e-11)
    np.testing.assert_allclose(a.off[[0, 2]], b.thermal, atol=1.e-11)
    np.testing.assert_allclose(s.steady(f, 0.).enhancement, 1.)


@pytest.mark.parametrize('relaxation', ['local', 'eigenstate'])
def test_site_interchange_anisotropy_and_point_dipole(relaxation):
    axes = Rotation.from_rotvec([1.2, -1.4, -.1]).as_matrix()
    a = np.arange(9).reshape(3, 3)/4
    gj = np.array([2., 1.99, 2.007])
    remote = np.diag([.05, -.08, .4])
    j = np.arange(9).reshape(3, 3)/20
    obs = []
    for k, rot in enumerate([np.eye(3), axes]):
        site = hf.Nucleus(.5, 5.585, rot @ a @ rot.T)
        r = [Radical(rot @ np.diag(gj) @ rot.T, (site,)), Radical(2.004)]
        if k:
            r.reverse()
        baths = BATHS if not k else [BATHS[1], BATHS[0], BATHS[2]]
        s = ce.CrossEffect(*r, rot @ Z, 3., baths, coupling_mhz=rot @ (j.T if k else j) @ rot.T,
                           remote_mhz=rot @ remote @ rot.T, microwave_axis=rot @ X,
                           separation_nm=rot @ [1.3, -.4, .6], relaxation=relaxation)
        y = s.steady([28049., 28095., 28113.], .000005)
        obs.append(np.c_[y.electrons[:, ::-1 if k else 1], y.nuclear])
    np.testing.assert_allclose(*obs, atol=1.e-10)


@pytest.mark.parametrize('slow, observed', [(False, .97449), (True, .9468)])
def test_karabanov_normalization(slow, observed):
    s, p, drive = karabanov(slow)
    sig = s.steady(1.e5, drive)
    assert -sig.nuclear[0]/p == pytest.approx(observed, abs=1.e-5)
    np.testing.assert_allclose(sig.off, [-p, -p, 0.], atol=1.e-12)
    with pytest.raises(ValueError):
        _ = sig.enhancement


def test_invalid_clusters():
    site = hf.Nucleus(.5, 5.585, 1.)
    r = Radical(2., (site,))
    with pytest.raises(ValueError):
        ce.matching(0., .1, .2)
    for first, second in [(Radical(), Radical()), (r, r), (Radical(2., (hf.Nucleus(1., 1., 0.),)), Radical())]:
        with pytest.raises(ValueError):
            ce.CrossEffect(first, second, Z, 1., BATHS)
    for kw in ({'microwave_axis': Z}, {'targets': [-2., 1., 0.]}, {'targets': [1.]},
               {'relaxation': 'unknown'}, {'coupling_mhz': [0., 7.e3, 0.]},
               {'relaxation': 'eigenstate', 'targets': [0., 0., 0.]}):
        with pytest.raises(ValueError):
            ce.CrossEffect(r, Radical(), Z, 1., BATHS, **kw)


def test_shared_hyperfine_cancels_in_opposite_electron_sector():
    # (S1z+S2z) I_x vanishes for one up and one down. Thus exchange
    # can shift the crossing but cannot open a nuclear avoided crossing.
    n, a, d = 8., .9, .7
    sep = np.sqrt(n*n-d*d)
    s = model(1.e5, 1.e5+sep, n, a, BATHS, remote_mhz=a*np.outer(Z, X), coupling_mhz=d)
    assert s.inner_gap_mhz < 1.e-8
    one = model(1.e5, 1.e5+sep, n, a, BATHS, coupling_mhz=d)
    assert one.inner_gap_mhz > .02


def test_local_and_resolved_baths_differ_for_unresolved_gap():
    baths = [dnp.Bath(309., .81)]*2+[dnp.Bath(4.e5, 100.)]
    cases = []
    for kind in ('local', 'eigenstate'):
        pair = model(28000., 28042.58, 42.58, 2., baths, coupling_mhz=[-.001, -.001, .002],
                     relaxation=kind, scale=28000.)
        assert pair.inner_gap_mhz < 1/(2*np.pi*.81)
        cases.append(pair.steady(28000., .5/28000.))
    assert cases[1].nuclear[0] > cases[0].nuclear[0]*100
    assert cases[1].off[2] > cases[0].off[2]*3
