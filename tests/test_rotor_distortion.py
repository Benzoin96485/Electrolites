"""Independent centrifugal distortion controls, including a Cartesian compliance solve."""
from itertools import combinations
import json

import numpy as np
import pytest
from pyscf.data import nist

from benchmarks.rotor_distortion import ARCHIVE, decks, decode, inertia_check, rows
from benchmarks.vpt2 import reference
from electrolites import anharmonic as an
from electrolites import rotor_distortion as rd
from electrolites import vibrational_rotor
from electrolites._harmonic_modes import _normal_modes

DATA = json.loads(ARCHIVE.read_text())['cases']


def asymmetric():
    """Six Hooke springs along the edges of a non-symmetric tetrahedron."""
    x = np.array([[0., 0., 0.], [.1, .3, 2.3], [-1.7, .9, -.5], [.6, -2.1, .2]])
    m = np.array([12., 15., 1., 2.])
    h = np.zeros((12, 12))
    for k, (i, j) in enumerate(combinations(range(4), 2)):
        u = x[i]-x[j]
        v = np.zeros_like(x)
        v[i] = u/np.linalg.norm(u)
        v[j] = -v[i]
        h += (.08+.03*k)*np.outer(v, v)
    return x, m, h


def _field(x, mass, h):
    w, u = _normal_modes(x, mass, h)
    u = u.reshape(len(w), -1, 3)
    d = u/np.sqrt(mass[None, :, None]*nist.AMU2AU*w[:, None, None])
    return dict(coords=x, mass=mass, displacement=d, omega=w, **an._rotor(x, mass, u, w))


def _inverse(x, m):
    r = x-m @ x/m.sum()
    mm = (m[:, None]*r).T @ r
    return np.linalg.inv(np.trace(mm)*np.eye(3)-mm)


@pytest.mark.parametrize('b,omega,mass,observed', [
    (1.93128087, 2169.81358, [12., 15.99491462], 6.12147e-6),  # CO
    (1.998241, 2358.57, [14.003074004]*2, 5.76e-6),           # nitrogen, estimate
])
def test_diatomic_relation_and_low_j_oscillator(b, omega, mass, observed):
    mu = nist.AMU2AU*mass[0]*mass[1]/sum(mass)
    axis = np.array([2., -3., 1.])/np.sqrt(14)
    x = np.array([np.zeros(3), axis*np.sqrt(an.CM/(2*mu*b))])+np.array([.3, -.4, .7])
    h = mu*(omega/an.CM)**2*np.outer(np.r_[-axis, axis], np.r_[-axis, axis])
    r = rd.from_hessian(x, mass, h)
    assert r['rotor'] == 'linear'
    np.testing.assert_allclose(r['rotational']*an.CM, b, atol=1.e-12)
    assert r['DJ']*an.CM == pytest.approx(4*b**3/omega**2, rel=1.e-12, abs=1.e-18)
    assert r['DJ']*an.CM == pytest.approx(observed, rel=.005, abs=0.)
    # A radial oscillator plus the linear term in B(r), in wavenumbers.
    lower = np.diag(np.sqrt(np.arange(1, 10)/2.), 1)
    for j in range(7):
        jj = j*(j+1)
        h0, h4 = rd.block(r, j)
        c = -2*b*jj*np.sqrt(2*b/omega)
        oscillator = np.diag(omega*np.arange(10)+b*jj)+c*(lower+lower.T)
        assert (h0+h4)[0, 0]*an.CM == pytest.approx(
            np.linalg.eigvalsh(oscillator)[0], abs=1.e-11)


def test_arbitrary_rotation_axis_by_constrained_cartesian_relaxation():
    x, mass, h = asymmetric()
    m = mass*nist.AMU2AU
    r = x-m @ x/m.sum()
    t = rd.from_hessian(x, mass, h)
    rigid = np.concatenate([np.broadcast_to(np.eye(3)[:, None], (3, len(m), 3)),
                            np.cross(np.eye(3)[:, None], r)])
    c = (rigid*(m/m.sum())[:, None]).reshape(6, -1)
    kkt = np.block([[h, c.T], [c, np.zeros((6, 6))]])
    rng = np.random.default_rng(173)
    for a in rng.normal(size=(24, 3)):
        # Hold angular momentum fixed, solve H dx = -grad(T_rot) with
        # mass-weighted position and orientation constrained to first order.
        v = _inverse(x, m) @ a
        g = (m[:, None]*((r @ v)[:, None]*v-(v @ v)*r)).ravel()
        dx = np.linalg.solve(kkt, np.r_[-g, np.zeros(6)])[:12]
        j = t['axes'].T @ a
        e4 = .25*np.einsum('abcd,a,b,c,d', t['tau'], j, j, j, j)
        assert e4 == pytest.approx(.5*g @ dx, rel=2.e-12, abs=1.e-22)
    assert np.linalg.eigvalsh(t['tau'].reshape(9, 9)).max() < 1.e-19
    # A generic molecule has nonzero off-diagonal inertia response.
    assert abs(t['tau'][0, 1, 2, 2]) > 1.e-14


def test_low_j_quantum_matrix_by_eliminating_one_phonon_states():
    x, mass, h = asymmetric()
    ff = _field(x, mass, h)
    t = rd.tensor(ff)
    h0, h4 = rd.block(t, 1)
    m = mass*nist.AMU2AU
    # Cartesian vector irrep of SO(3), independent of body-frame ladders.
    spin = -1j*np.cross(np.eye(3)[:, None], np.eye(3))
    pairs = spin[:, None] @ spin[None, :]
    rigid = .5*np.einsum('ab,abxy->xy', _inverse(x, m), pairs)

    def correction(step):
        off = []
        for d in ff['displacement']:
            plus, minus = (_inverse(x+s*d, m) for s in (step, -step))
            # <0|q_i|1_i> = 1/sqrt(2)
            off.append(np.einsum('ab,abxy->xy', (plus-minus)/(4*step*np.sqrt(2)), pairs))
        coupling = np.hstack(off)
        den = np.diag(np.repeat(ff['omega'], 3))
        return -coupling @ np.linalg.solve(den, coupling.conj().T)

    a, b = correction(.002), correction(.001)
    direct = (4*b-a)/3
    assert np.linalg.norm(direct-b) < np.linalg.norm(direct-a)
    for lhs, rhs in [(h4, direct), (h0, rigid), (h0+h4, rigid+direct)]:
        np.testing.assert_allclose(np.linalg.eigvalsh(lhs), np.linalg.eigvalsh(rhs),
                                   rtol=2.e-10, atol=1.e-20)


def test_field_and_axis_covariance():
    x, m, h = asymmetric()
    f = _field(x, m, h)
    r = rd.tensor(f)
    np.testing.assert_allclose(np.diagonal(r['dB'], axis1=1, axis2=2).T,
                               f['inverse_inertia1'], rtol=1.e-12)
    for j in (0, 1, 2, 4, 6):
        h0, h4 = rd.block(r, j)
        np.testing.assert_allclose(np.linalg.eigvalsh(h0),
                                   np.sort(vibrational_rotor._shell(r['rotational'], j)[0]),
                                   rtol=1.e-12)
        np.testing.assert_allclose(h4, h4.conj().T)
        assert np.linalg.eigvalsh(h4).max() <= 1.e-18
    rng = np.random.default_rng(44)
    o = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    transform = np.kron(np.eye(len(x)), o)
    rotated = rd.from_hessian(x @ o+np.array([5., -4., .7]), m,
                              transform.T @ h @ transform)
    align = r['axes'].T @ o @ rotated['axes']
    expected = np.einsum('ia,jb,kc,ld,ijkl->abcd', align, align, align, align, r['tau'])
    np.testing.assert_allclose(rotated['tau'], expected, atol=1.e-20, rtol=1.e-11)
    p = [3, 0, 2, 1]
    pp = np.arange(12).reshape(4, 3)[p].ravel()
    other = rd.from_hessian(x[p], m[p], h[np.ix_(pp, pp)])
    for a, b in zip(rd.block(other, 3), rd.block(r, 3), strict=True):
        np.testing.assert_allclose(np.linalg.eigvalsh(a), np.linalg.eigvalsh(b), rtol=1.e-11)


def test_accidental_degeneracy_and_axis_choice():
    # Non-isotropic force constants on a regular tetrahedral geometry.
    x = np.array([[1., 1., 1.], [-1., -1., 1.], [1., -1., -1.], [-1., 1., -1.]])
    m = np.ones(4)
    h = np.diag(np.linspace(.1, .4, 12))
    f = _field(x, m, h)
    a = rd.tensor(f)
    rot = np.linalg.qr(np.random.default_rng(54).normal(size=(3, 3)))[0]
    b = rd.tensor(dict(f, axes=f['axes'] @ rot))
    assert not np.allclose(a['tau'], b['tau'], atol=1.e-17)
    for j in (1, 2, 3):
        np.testing.assert_allclose(np.linalg.eigvalsh(rd.block(a, j)[1]),
                                   np.linalg.eigvalsh(rd.block(b, j)[1]), atol=1.e-19)


def test_bad_inputs_and_linear_singularity():
    x, m, h = asymmetric()
    f = _field(x, m, h)
    r = rd.tensor(f)
    for j in (True, -1, 1.5):
        with pytest.raises(ValueError, match='integer'):
            rd.block(r, j)
    for more in (dict(rotor='linear'), dict(mass=m[::-1]), dict(omega=-f['omega']),
                 dict(axes=f['axes'][:, ::-1]), dict(rotational=2*f['rotational']),
                 dict(displacement=f['displacement']*1.1)):
        with pytest.raises(ValueError):
            rd.tensor(dict(f, **more))
    t = r['tau'].copy()
    t[1, 2, 1, 2] += .001
    with pytest.raises(ValueError, match='symmetries'):
        rd.block(dict(r, tau=t), 2)
    for inputs in ((x, m, -h), (x, -m, h), (x*0, m, h)):
        with pytest.raises(ValueError):
            rd.from_hessian(*inputs)
    with pytest.raises(ValueError, match='linear'):
        rd.from_hessian([[0., 0., 0.], [1., 1.e-5, 0.], [2., 0., 0.]], [1.]*3, np.eye(9))


@pytest.mark.parametrize('name', DATA)
def test_native_hessian(name):
    row = DATA[name]
    assert row['input'] == dict(decks())[name]
    x, m, h = decode(row)
    t = rd.from_hessian(x, m, h)
    tau = np.array(row['tau_cm'], float).reshape((3,)*4)
    if name == 'hcn':
        assert (~np.isfinite(tau)).sum() == 65
        tau = tau[1:, 1:, 1:, 1:]
        assert t['DJ']*an.CM == pytest.approx(2.407035146936e-6, abs=1.e-14)
    else:
        simplified, full, asymmetry = inertia_check(row)
        assert simplified < 5.e-10 and asymmetry > 1.e-7
        assert full == pytest.approx(.5*asymmetry, abs=5.e-10)
    tolerance = {'nh2': 2.e-8, 'h2o': 2.e-8, 'h2co': 3.e-10, 'hcn': 3.e-12}
    np.testing.assert_allclose(t['tau']*an.CM, tau, rtol=0, atol=tolerance[name])


def _cupy():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    return cp


@pytest.mark.parametrize('name', DATA)
@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_independent_scf(name, backend):
    gpu = backend == 'gpu'
    if gpu:
        cp = _cupy()
    mf = reference(rows()[name], gpu=gpu)
    if gpu:
        assert isinstance(mf.mo_coeff, cp.ndarray)
    opt = dict(gradient_tol=1.e-3 if name == 'hcn' else 1.e-5)
    tol0 = mf.conv_tol_cpscf
    t = rd.from_scf(mf, **opt)
    assert t['response_residual'] <= 1.e-8
    assert mf.conv_tol_cpscf == tol0
    tau = np.array(DATA[name]['tau_cm'], float).reshape((3,)*4)
    if name == 'hcn':
        tau = tau[1:, 1:, 1:, 1:]
    tol = {'nh2': 3.e-8, 'h2o': 3.e-8, 'h2co': 5.e-10, 'hcn': 5.e-12}
    np.testing.assert_allclose(t['tau']*an.CM, tau, rtol=0, atol=tol[name])
    if gpu:
        cpu = rd.from_scf(reference(rows()[name]), **opt)
        np.testing.assert_allclose(t['tau']*an.CM, cpu['tau']*an.CM,
                                   rtol=1.e-7, atol=1.e-10)
    if not gpu and name == 'h2o':
        # A full VPT2 field carries identical equilibrium information.
        full = rd.tensor(an.force_field(mf))
        np.testing.assert_allclose(t['tau'], full['tau'], rtol=1.e-7, atol=1.e-14)
        with pytest.raises(ValueError, match='optimize'):
            rd.from_scf(mf, gradient_tol=0.)
        mf.converged = False
        with pytest.raises(ValueError, match='converge'):
            rd.from_scf(mf)


@pytest.mark.parametrize('name', ['h2o', 'nh2'])
def test_ks_internal_hessian(name):
    from benchmarks.rotor_distortion_ks import numerical, reference as ks

    mf = ks(name)
    analytic = rd.from_scf(mf)
    large, small, extrapolated = numerical(mf)
    for key, tol in [('tau', 5.e-9), ('omega', 1.e-3)]:
        def error(t):
            return abs(t[key]-analytic[key]).max()*an.CM
        assert 3.0 < error(large)/error(small) < 5.0
        assert error(extrapolated) < tol


@pytest.mark.parametrize('name', ['h2o', 'nh2'])
def test_ks_device_gpu(name):
    from benchmarks.rotor_distortion_ks import reference as ks

    cp = _cupy()
    mf = ks(name, gpu=True)
    assert isinstance(mf.mo_coeff, cp.ndarray)
    gpu = rd.from_scf(mf)
    cpu = rd.from_scf(ks(name))
    assert gpu['response_residual'] <= 1.e-8
    tau = abs(gpu['tau']-cpu['tau']).max()*an.CM
    print(name, 'CPU/GPU tau (cm^-1)', tau, 'device residual', gpu['response_residual'])
    assert tau < 1.e-8
