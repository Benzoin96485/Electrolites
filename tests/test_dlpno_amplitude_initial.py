import numpy as np
import pytest
from types import SimpleNamespace
from electrolites.dlpno.amplitude_initial import rotate_pair,install
from electrolites.dlpno.amplitude_initial import install_open


def test_open_rotation_rechecks_nearly_dependent_paos_before_polar():
    from electrolites.dlpno.amplitude_initial import _spin_rotation, _rotation
    overlap = 1.-1e-9
    metric = np.array([[1., overlap], [overlap, 1.]])
    old = np.array([[1.], [-1.]]) / np.sqrt(2*(1-overlap))
    info = dict(precision_recoveries=0)
    if np.finfo(np.longdouble).eps < np.finfo(np.float64).eps:
        recover = _rotation(-old, old, metric, 1e-9) is None
        u = _spin_rotation(-old, old, metric, 1e-9, info)
        np.testing.assert_allclose(u, [[-1.]], rtol=0., atol=1e-14)
        assert info['precision_recoveries'] == int(recover)
    # Polar projection alone could hide a normalization or subspace error.
    for bad in (2*old, np.array([[1.], [1.]])/np.sqrt(2*(1+overlap))):
        assert _spin_rotation(bad, old, metric, 1e-9, info) is None


def test_dual_frame_rotation_distinguishes_normalization_from_subspace_change():
    from electrolites.dlpno.amplitude_initial import _spin_rotation, _rotation
    # The two self metrics pass, but their common normalization defect
    # enters twice when the overlap is used directly as a rotation.
    metric = np.diag([1.-7.e-10, 1.-7.e-10, 1.])
    new = np.eye(3)[:, :2]
    transform = np.array([[.6, -.8], [.8, .6]])
    old = new @ transform
    assert _rotation(new, old, metric, 1.e-9) is None
    info = dict(precision_recoveries=0)
    actual = _spin_rotation(new, old, metric, 1.e-9, info)
    np.testing.assert_allclose(actual, transform, atol=1.e-14, rtol=0.)
    assert info['dual_frame_recoveries'] == 1
    # The additional component passes the Gram tests but the frames no
    # longer reconstruct one another to the specified metric tolerance.
    shifted = old.copy()
    shifted[2, 0] = 1.e-7
    for bad in (shifted, old * (1.+2.e-9), np.full_like(old, np.nan)):
        assert _spin_rotation(new, bad, metric, 1.e-9, info) is None
    assert info['dual_frame_recoveries'] == 1


def test_open_transport_keeps_weak_pairs_and_separate_spin_gauges():
    from scipy.linalg import block_diag
    rng = np.random.default_rng(75)
    orb = SimpleNamespace(C_lmo=np.eye(3)[:, :2], C_pao=np.eye(3), S_pao=np.eye(3))
    pl = SimpleNamespace(pairs=[(0, 0), (0, 1), (1, 0), (1, 1)], ij=np.arange(4).reshape(2, 2))
    so = [(0, 0), (1, 0), (0, 1)]
    common = dict(orb=orb, pl=pl, so=so, strong=[True, False, False, True],
                  pao=[np.arange(3)]*4)
    xa, xb = np.eye(3)[:, :2], np.eye(4)[:, [0, 1, 3]]
    singles = [rng.normal(size=5) for _ in so]
    t = rng.normal(size=(5, 5))
    old = SimpleNamespace(**common, Xa=[xa]*4, Xb=[xb]*4, T1=singles, T2={(0, 2): t})
    ua, ub = np.diag([-1., 1.]), np.linalg.qr(rng.normal(size=(3, 3)))[0]
    u = block_diag(ua, ub)
    weak = rng.normal(size=(5, 5))
    state = SimpleNamespace(**common, so_index={k: i for i, k in enumerate(so)},
                            Xa=[xa@ua]*4, Xb=[xb@ub]*4, sop_of={0: [(0, 2), (2, 0)]},
                            ns=1, nv=lambda p: 5, T2={(0, 1): weak})
    report = install_open(state, old)
    assert (report['weak'], report['doubles'], report['singles']) == (1, 1, 3)
    assert state.T2[0, 1] is weak
    np.testing.assert_allclose(state.T2[0, 2], u.T @ t @ u, atol=1e-14)
    np.testing.assert_array_equal(state.T2[2, 0], -state.T2[0, 2])
    np.testing.assert_allclose(state._gradient_ccsd_initial_t1[2], u.T @ singles[2])
    # Matching frames with a common metric defect must force a solve.
    state.Xa[0] = xa @ ua * (1.+1.e-9)
    old.Xa[0] = xa * (1.+1.e-9)
    failed = install_open(state, old)
    assert failed['fallback'] == 1 and not failed['refinement_guesses']
    state.T2[0, 2] = np.zeros_like(t)
    report = install_open(state, old, refine_guess=True)
    assert report['fallback'] == report['refinement_guesses'] == 1
    np.testing.assert_allclose(state.T2[0, 2], u.T @ t @ u, atol=1e-14)
    state.Xb[0] = np.eye(4)[:, :3]
    report = install_open(state, old, refine_guess=True)
    assert report['fallback'] == 1 and not report['refinement_guesses']


def test_refinement_guess_rejects_singular_or_shifted_frames():
    from electrolites.dlpno.amplitude_initial import _dual_frame_rotation
    metric = np.eye(3)
    singular = np.ones((3, 2))
    old = np.eye(3)[:, :2] * (1.+1e-9)
    shifted = old.copy()
    shifted[2, 0] = 1e-7
    for x, y in [(singular, singular), (old, shifted), (old, 2*old)]:
        assert _dual_frame_rotation(x, y, metric, 1e-9, refinement=True) is None


def fixture():
    rng=np.random.default_rng(713)
    a=rng.normal(size=(6,6));metric=a@a.T+np.eye(6)
    q=np.linalg.qr(rng.normal(size=(6,6)))[0]
    full=np.linalg.solve(np.linalg.cholesky(metric).T,q)
    return rng,metric,full

@pytest.mark.parametrize('kind',['sign','rotation'])
def test_transport_preserves_ao_amplitudes(kind):
    rng,metric,full=fixture();old=full[:,:3]
    rotation=np.diag([-1.,1.,-1.]) if kind=='sign' else np.linalg.qr(rng.normal(size=(3,3)))[0]
    new=old@rotation;t=rng.normal(size=(3,3));single=rng.normal(size=3)
    transported,u=rotate_pair(new,old,metric,t)
    np.testing.assert_allclose(new@transported@new.T,old@t@old.T,atol=2e-14)
    np.testing.assert_allclose(new@(u@single),old@single,atol=2e-14)
    np.testing.assert_allclose(u,rotation.T,atol=2e-14)

@pytest.mark.parametrize('kind',['different_subspace','rank_change','nonorthogonal','nonfinite'])
def test_refuse_invalid_transport(kind):
    rng,metric,full=fixture();old=full[:,:3];new=old.copy();t=np.eye(3)
    if kind=='different_subspace':new[:,2]=full[:,3]
    if kind=='rank_change':new=new[:,:2]
    if kind=='nonorthogonal':new*=2
    if kind=='nonfinite':t[0,0]=np.nan
    assert rotate_pair(new,old,metric,t) is None


def test_install_and_fallback_without_mutating_reference():
    rng,metric,full=fixture();old=full[:,:3];rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
    orb=SimpleNamespace(C_lmo=np.ones((6,1)),C_pao=np.eye(6),S_pao=metric)
    pl=SimpleNamespace(pairs=np.array([[0,0]]),ij={(0,0):0})
    t=rng.normal(size=(3,3));single=rng.normal(size=3)
    base=SimpleNamespace(orb=orb,pl=pl,pao=[np.arange(6)],X=[old],T=[t.copy()],T1=[single.copy()])
    state=SimpleNamespace(orb=orb,pl=pl,n=1,strong=np.ones(1,dtype=bool),pao=[np.arange(6)],X=[old@rotation],T=[np.zeros((3,3))])
    report=install(state,base);assert report['transported_pairs']==report['transported_singles']==1
    np.testing.assert_allclose(state.T[0],rotation.T@t@rotation,atol=2e-14)
    np.testing.assert_allclose(state._gradient_ccsd_initial_t1[0],rotation.T@single,atol=2e-14)
    np.testing.assert_array_equal(base.T[0],t);np.testing.assert_array_equal(base.T1[0],single)
    state.X=[full[:,[0,1,3]]];state.T=[np.zeros((3,3))]
    report=install(state,base);assert report['fallback_pairs']==1
    np.testing.assert_array_equal(state.T[0],np.zeros((3,3)))
    state.orb=SimpleNamespace(**vars(orb));state.orb.C_lmo=-orb.C_lmo
    report=install(state,base);assert report['transported_pairs']==0 and 'reason' in report


def test_weak_pairs_keep_current_mp2_values():
    rng,metric,full=fixture();old=full[:,:3]
    orb=SimpleNamespace(C_lmo=np.ones((6,1)),C_pao=np.eye(6),S_pao=metric)
    pl=SimpleNamespace(pairs=np.array([[0,0]]),ij={(0,0):0})
    base=SimpleNamespace(orb=orb,pl=pl,pao=[np.arange(6)],X=[old],T=[np.eye(3)*77],T1=[np.ones(3)])
    original=rng.normal(size=(3,3))
    state=SimpleNamespace(orb=orb,pl=pl,n=1,strong=np.zeros(1,dtype=bool),pao=[np.arange(6)],X=[old],T=[original])
    report=install(state,base)
    assert report['transported_pairs']==0 and report['preserved_weak_pairs']==1
    assert state.T[0] is original
    np.testing.assert_array_equal(state._gradient_ccsd_initial_t1[0],np.zeros(3))
