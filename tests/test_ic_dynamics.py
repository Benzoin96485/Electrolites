"""Direct exponential, analytic crossings and state-preparation checks for finite-mode IC."""
from functools import reduce

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import constants
from scipy.linalg import expm

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks.ic_dynamics import parity_reference, pyrazine
from electrolites import nonradiative as nr
from electrolites.vibronic import _KT

RAD = (constants.h*constants.c*100)/constants.hbar*1.e-15
FREQ = np.array([380., 740.])
LEVELS = (3, 4)
H = np.array([[310., 12.+57j], [12.-57j, -90.]])
G = np.array([[[130., -170.], [235.-31j, -73.+119j]],
              [[235.+31j, -73.-119j], [63., 110.]]])
TIMES = np.array([0., .3, 2., 4.5, 31., 100.])
MODEL = dict(frequency=FREQ, hamiltonian=H, slopes=G, levels=LEVELS, time_fs=TIMES)


def dense_operators():
    """Explicit Kronecker matrices with separate electronic and mode operators."""
    n = np.prod(LEVELS)
    h = np.kron(H, np.eye(n))
    obs = {}
    for m, (nu, k) in enumerate(zip(FREQ, LEVELS)):
        ops = [np.eye(lv) for lv in LEVELS]
        ops[m] = np.diag(np.sqrt(np.arange(1, k)), 1)
        a = reduce(np.kron, ops)
        q = (a+a.T)/np.sqrt(2.)
        p = (a-a.T)/(1j*np.sqrt(2.))
        number = a.T @ a
        h += np.kron(G[:, :, m], q) + np.kron(nu*np.eye(2), number)
        ops[m] = np.diag([0.]*(k-1)+[1.])
        edge = reduce(np.kron, ops)
        # Extend just this mode by one. The extra row of the larger
        # position operator projects all omitted Hamiltonian components.
        large = np.diag(np.sqrt(.5*np.arange(1, k+1)), 1)
        ops[m] = (large+large.T)[k:, :k]
        missed = np.kron(G[:, :, m], reduce(np.kron, ops))
        obs.setdefault('boundary_residual', []).append(missed.conj().T @ missed)
        for name, op in [('coordinate', q), ('momentum', p), ('occupation', number),
                         ('boundary_population', edge)]:
            obs.setdefault(name, []).append(np.kron(np.eye(2), op))
    return h, obs


def check_density(data, density, ket=None):
    h, obs = dense_operators()
    e = np.trace(h @ density)
    assert_allclose(data['energy'], e.real, atol=2.e-9, rtol=0.)
    for t, time in enumerate(TIMES):
        u = expm(-1j*RAD*time*h)
        rho = u @ density @ u.conj().T
        reduced = rho.reshape(2, 12, 2, 12).trace(axis1=1, axis2=3)
        for name, ops in obs.items():
            expected = [np.trace(a @ rho).real for a in ops]
            if name == 'boundary_residual':
                assert_allclose(data[name][t], np.sqrt(expected), atol=1.e-9, rtol=0.)
            else:
                assert_allclose(data[name][t], expected, atol=2.e-11, rtol=0.)
        p = np.diag(rho).real.reshape(2, *LEVELS).sum(axis=0)
        for m, probs in enumerate(data['level_population']):
            assert_allclose(probs[t], p.sum(axis=1-m), atol=2.e-11, rtol=0.)
        assert_allclose(data['electronic_density'][t], reduced, atol=2.e-11, rtol=0.)
        assert_allclose(data['population'][t], np.diag(reduced).real, atol=2.e-11, rtol=0.)
        assert_allclose(data['purity'][t], np.trace(reduced @ reduced).real, atol=2.e-11, rtol=0.)
        assert_allclose(data['autocorrelation'][t], np.trace(u @ density), atol=2.e-11, rtol=0.)
    if ket is not None:
        assert_allclose(data['final_packet'].ravel(), u @ ket, atol=2.e-11, rtol=0.)
    else:
        assert data['final_packet'] is None
    assert data['max_norm_error'] < 1.e-11
    assert data['truncation_bound'] <= 1.e-11


@pytest.mark.parametrize('window', [1, 4, 16])
def test_entangled_packet_and_restart(spectral_backend, window):
    rng = np.random.default_rng(8171)
    x = rng.normal(size=(2, *LEVELS))+1j*rng.normal(size=(2, *LEVELS))
    x /= np.linalg.norm(x)
    out = nr.ic_dynamics(**MODEL, packet=x, backend=spectral_backend, window=window, resolve_levels=True)
    assert out['spectral_backend'] == spectral_backend
    check_density(out, np.outer(x, x.conj()), x.ravel())
    a = nr.ic_dynamics(**dict(MODEL, time_fs=[42.]), packet=x, backend=spectral_backend)
    b = nr.ic_dynamics(**dict(MODEL, time_fs=[58.]), packet=a['final_packet'], backend=spectral_backend)
    assert_allclose(out['final_packet'], b['final_packet'], atol=3.e-11, rtol=0.)


def test_thermal_density_and_purity(spectral_backend):
    rho = np.array([[.6, .15j], [-.15j, .4]])
    temp = 620.
    out = nr.ic_dynamics(**MODEL, initial=rho, temperature=temp, backend=spectral_backend,
                         thermal_tol=0., resolve_levels=True)
    assert out['packet_count'] == 24 and out['thermal_discarded'] == 0.
    beta = 1./(_KT*temp)
    w = [np.exp(-beta*nu*np.arange(k)) for nu, k in zip(FREQ, LEVELS)]
    p = np.kron(*w)
    total = np.prod(1./(1.-np.exp(-beta*FREQ)))
    assert_allclose(out['thermal_basis_tail'], 1.-p.sum()/total, atol=2.e-15)
    check_density(out, np.kron(rho, np.diag(p/p.sum())))


def test_electronic_and_nuclear_covariance(spectral_backend):
    initial = np.array([.6, .8j])
    a = nr.ic_dynamics(**MODEL, initial=initial, quanta=(1, 3), backend=spectral_backend)
    u = np.array([[.8, .6j], [.6j, .8]]) @ np.diag(np.exp([.4j, -.2j]))
    g = np.einsum('ia,ijm,jb->abm', u.conj(), G, u)[:, :, ::-1]*[1., -1.]
    b = nr.ic_dynamics(FREQ[::-1], TIMES, initial=u.conj().T @ initial, quanta=(3, 1),
                       hamiltonian=u.conj().T @ H @ u, slopes=g, levels=LEVELS[::-1],
                       backend=spectral_backend)
    assert_allclose(b['electronic_density'], u.conj().T @ a['electronic_density'] @ u, atol=2.e-11)
    for key in ('coordinate', 'momentum'):
        assert_allclose(b[key], a[key][:, ::-1]*[1., -1.], atol=2.e-11)
    for key in ('occupation', 'boundary_population', 'boundary_residual'):
        assert_allclose(b[key], a[key][:, ::-1], atol=2.e-11)
    assert_allclose(b['autocorrelation'], a['autocorrelation'], atol=2.e-11)
    # The initial n=1 ket changes sign upon axis reversal.
    aligned = np.einsum('ia,imn->anm', u.conj(), a['final_packet'])
    assert_allclose(b['final_packet'], -aligned*[1., -1., 1.], atol=2.e-11)


@pytest.mark.parametrize('temperature', [0., 280.])
def test_crossing_exact_bath(temperature, spectral_backend):
    # H = w*n + g*sigma_x*Q at exact degeneracy. In the sigma_x basis
    # the packets receive opposite displacements. Their overlap is the
    # thermal characteristic function of a displacement operator.
    w, g = 1420., 610.
    h = np.zeros((2, 2))
    out = nr.ic_dynamics([w], TIMES, hamiltonian=h, slopes=[[[0.], [g]], [[g], [0.]]],
                         initial=1, temperature=temperature, levels=32, thermal_tol=1.e-13,
                         backend=spectral_backend)
    theta = w*RAD*TIMES
    mean = 1./np.expm1(w/(_KT*temperature)) if temperature else 0.
    displacement = (g/w)**2*(1.-np.cos(theta))
    expected = .5*(1.-np.exp(-2.*displacement*(2*mean+1)))
    assert_allclose(out['population'][:, 1], expected, atol=2.e-11, rtol=0.)
    assert_allclose(out['occupation'][:, 0], mean+displacement, atol=2.e-11, rtol=0.)
    assert_allclose(out['electronic_density'][:, 0, 1], 0., atol=2.e-12)


def test_displaced_oscillator_phase(spectral_backend):
    w, g, energy = 935., 510., 42603.
    r = nr.ic_dynamics([w], TIMES, hamiltonian=[[energy]], slopes=[[[g]]],
                       initial=1, levels=28, backend=spectral_backend)
    t = RAD*TIMES
    f = g/w
    exact = np.exp(-1j*energy*t + .5*f*f*(np.exp(-1j*w*t)-1.+1j*w*t))
    assert_allclose(r['autocorrelation'], exact, atol=2.e-11, rtol=0.)
    assert_allclose(r['coordinate'][:, 0], f*(np.cos(w*t)-1.), atol=2.e-11)
    assert_allclose(r['momentum'][:, 0], -f*np.sin(w*t), atol=2.e-11)


@pytest.mark.parametrize('gap', [780., 1200.])
def test_weak_coupling_and_resonance(gap, spectral_backend):
    w = 1200.
    t = np.arange(1., 20.)
    exact = .5*(RAD*t*np.sinc(.5*RAD*(gap-w)*t/np.pi))**2
    errors = []
    for g in (5., 2.5, 1.25):
        r = nr.ic_dynamics([w], t, hamiltonian=np.diag([0., gap]), initial=2,
                           slopes=[[[0.], [g]], [[g], [0.]]], levels=8, backend=spectral_backend)
        errors.append(max(abs(r['population'][:, 0]/g**2-exact)))
    assert_allclose(np.array(errors[:-1])/errors[1:], 4., rtol=2.e-4)
    assert errors[-1] < 5.e-11


def test_pyrazine_parity_exponential(spectral_backend):
    levels = 4, 5, 3, 3
    args = pyrazine(levels)
    ref = parity_reference(levels, stop=36., samples=13)
    r = nr.ic_dynamics(**args, time_fs=np.linspace(0., 36., 13), backend=spectral_backend)
    assert_allclose(r['population'][:, 1], ref['s2'], atol=5.e-11, rtol=0.)
    for name in ('occupation', 'autocorrelation'):
        assert_allclose(r[name], ref[name], atol=5.e-11, rtol=0.)
    assert_allclose(r['electronic_density'][:, 0, 1], 0., atol=1.e-14)
    assert r['boundary_population'].max() > .1
    assert r['max_energy_drift'] < 1.e-7


def test_thermal_shell_and_dropped_mass(spectral_backend):
    # Each extra quantum reduces the Boltzmann weight by 1/3. The cutoff
    # permits dropping one but not both of (0,1), (1,0). Retain both.
    m = dict(MODEL, frequency=[440., 440.], temperature=440./(_KT*np.log(3.)),
             initial=1, levels=3, thermal_tol=.4, backend=spectral_backend)
    a = nr.ic_dynamics(**m)
    assert a['packet_count'] == 3
    assert_allclose(a['packet_weights'], [3./5., 1./5., 1./5.], atol=1.e-14)
    assert_allclose(a['thermal_basis_tail'], 1.-(26./27.)**2, atol=1.e-14)
    assert_allclose(a['thermal_discarded'], 34./169., atol=1.e-14)
    assert_allclose(a['occupation'][0], [.2, .2], atol=1.e-14)
    assert_allclose(a['initial_energy'], H[0, 0].real+176., atol=2.e-10)
    assert a['final_packet'] is None
    with pytest.raises(ValueError, match='needs 3 packets'):
        nr.ic_dynamics(**m, max_packets=2)
    with pytest.raises(ValueError, match='needs 18 packets'):
        nr.ic_dynamics(**dict(m, initial=.5*np.eye(2), thermal_tol=0., max_packets=17))


def test_cutoff_changes_populations_despite_conserved_norm(spectral_backend):
    t = np.linspace(0., 25., 60)
    w, g = 920., 1130.
    expected = .5*(1.-np.exp(-2.*(g/w)**2*(1.-np.cos(w*RAD*t))))
    err, edge = [], []
    for size in (3, 12, 34):
        out = nr.ic_dynamics([w], t, hamiltonian=np.zeros((2, 2)), levels=size, initial=1,
                             slopes=[[[0.], [g]], [[g], [0.]]], backend=spectral_backend)
        assert out['max_norm_error'] < 1.e-11
        assert out['max_energy_drift'] < 1.e-7
        err.append(max(abs(out['population'][:, 1]-expected)))
        edge.append(out['boundary_population'].max())
    assert err[0] > .05 and err[0] > err[1] > err[2] and err[2] < 1.e-11
    assert edge[0] > edge[1] > edge[2] and edge[2] < 1.e-12


def test_time_origin_and_energy_shift(spectral_backend):
    m = dict(MODEL, initial=2, backend=spectral_backend, quanta=[2, 3])
    a = nr.ic_dynamics(**m)
    offset = 146310.
    b = nr.ic_dynamics(**dict(m, time_fs=TIMES[1:], hamiltonian=H+offset*np.eye(2)))
    assert_allclose(a['boundary_population'][0], 1.)
    assert_allclose(b['electronic_density'], a['electronic_density'][1:], atol=1.e-10)
    phase = np.exp(-1j*RAD*TIMES[1:]*offset)
    assert_allclose(b['autocorrelation'], a['autocorrelation'][1:]*phase, atol=1.e-10)
    assert_allclose(b['final_packet'], a['final_packet']*phase[-1], atol=1.e-10)
    assert_allclose(b['initial_energy'], offset+H[1, 1]+FREQ @ [2, 3], atol=1.e-8, rtol=0.)
    assert b['max_energy_drift'] == abs(b['energy']-b['initial_energy']).max()
    assert sum(a['chebyshev_orders']) == sum(b['chebyshev_orders'])
    zero = nr.ic_dynamics(**dict(m, time_fs=[0.]))
    assert zero['chebyshev_orders'] == (0,) and zero['truncation_bound'] == 0.
    assert_allclose(zero['population'], [[0., 1.]])
    assert zero['level_population'] is None


def test_dark_boundary(spectral_backend):
    # Even a fully occupied last number state cannot escape if the
    # electronic vector is in the nullspace of its slope matrix.
    r = nr.ic_dynamics([780.], TIMES, hamiltonian=np.zeros((2, 2)), levels=3,
                       slopes=[[[610.], [610.]], [[610.], [610.]]],
                       initial=np.array([1., -1.])/np.sqrt(2.), quanta=[2],
                       backend=spectral_backend)
    assert_allclose(r['boundary_population'], 1., atol=2.e-12)
    assert_allclose(r['boundary_residual'], 0., atol=1.e-9)


@pytest.mark.parametrize('invalid,match', [
    ({'time_fs': np.array([3, 1], dtype=np.uint64)}, 'time_fs'),
    ({'time_fs': [1., 1.]}, 'time_fs'),
    ({'time_fs': [-.1]}, 'time_fs'),
    ({'time_fs': [1., np.nan]}, 'time_fs'),
    ({'time_fs': []}, 'time_fs'),
    ({'time_fs': [1j]}, 'time_fs'),
    ({'frequency': [0., 450.]}, 'frequencies'),
    ({'hamiltonian': [10.]}, 'Hamiltonian'),
    ({'hamiltonian': [[1., 1.], [0., 2.]]}, 'Hermitian Hamiltonian'),
    ({'slopes': G*1j}, 'Hermitian slopes'),
    ({'levels': [3, 1]}, 'oscillator'),
    ({'max_dimension': 23}, 'max_dimension'),
    ({'window': 0}, 'window'),
    ({'resolve_levels': 1}, 'resolve_levels'),
    ({'max_steps': True}, 'max_steps'),
    ({'max_steps': 15}, 'max_steps'),
    ({'max_packets': 0}, 'max_packets'),
    ({'tol': 1.}, 'tol'),
    ({'tol': -1.}, 'tol'),
    ({'thermal_tol': 1.}, 'tol'),
    ({'temperature': -.5}, 'temperature'),
    ({'quanta': [0, 4]}, 'occupation'),
    ({'quanta': [0., 1.]}, 'occupation'),
    ({'quanta': [1, 1], 'temperature': 100.}, 'either'),
    ({'initial': 0}, 'one-based'),
    ({'initial': 3}, 'one-based'),
    ({'initial': None}, 'supply initial'),
    ({'initial': [1., .1j]}, 'normalized electronic'),
    ({'initial': [[0., .5], [0., 1.]]}, 'Hermitian'),
    ({'initial': np.diag([-.01, 1.01])}, 'positive semidefinite'),
    ({'initial': np.eye(2)}, 'unit trace'),
    ({'initial': None, 'packet': np.zeros((2, *LEVELS))}, 'normalized vibronic'),
    ({'packet': [1.]}, 'packet alone'),
    ({'backend': 'auto'}, 'spectral backend'),
])
def test_guards(invalid, match):
    with pytest.raises(ValueError, match=match):
        nr.ic_dynamics(**{**MODEL, 'initial': 1, **invalid})


def test_jahn_teller_rotation_and_angular_momentum(spectral_backend):
    # H = w*(n_x+n_y) + g*(x*sigma_z+y*sigma_x).
    # Jz = x*p_y - y*p_x + sigma_y/2 commutes with the untruncated H.
    sigma_y = np.array([[0., -1j], [1j, 0.]])
    slopes = 700.*np.array([[[1., 0.], [0., 1.]], [[0., 1.], [-1., 0.]]])
    vector = np.array([.8, .6j])
    args = dict(frequency=[1100.]*2, time_fs=[0., 3., 8., 14.], hamiltonian=np.zeros((2, 2)),
                initial=vector, backend=spectral_backend, levels=22)
    rotation = np.array([[.6, -.8], [.8, .6]])
    a = nr.ic_dynamics(**args, slopes=slopes)
    b = nr.ic_dynamics(**args, slopes=slopes @ rotation)
    # A rectangular cutoff is not invariant under arbitrary mode rotations.
    # Check the converged observables, including signed momenta.
    assert a['boundary_population'].max() < 1.e-13
    assert_allclose(b['electronic_density'], a['electronic_density'], atol=1.e-10, rtol=0.)
    assert_allclose(b['coordinate'], a['coordinate'] @ rotation, atol=1.e-10, rtol=0.)
    assert_allclose(b['momentum'], a['momentum'] @ rotation, atol=1.e-10, rtol=0.)
    assert_allclose(b['occupation'].sum(axis=1), a['occupation'].sum(axis=1), atol=1.e-10, rtol=0.)
    psi = a['final_packet']
    ladder = np.diag(np.sqrt(np.arange(1, args['levels'])), 1)
    lz = 2.*np.vdot(ladder @ psi, psi @ ladder.T).imag
    spin = np.trace(a['electronic_density'][-1] @ sigma_y).real
    assert abs(lz) > .05
    assert_allclose(lz+spin/2., np.vdot(vector, sigma_y @ vector).real/2., atol=2.e-11, rtol=0.)


def test_polynomial_budget_is_for_entire_trajectory():
    # Deliberately coarse tolerances make any unreported norm correction
    # or confusion between a per-window and total error observable.
    h, _ = dense_operators()
    x = np.eye(24, dtype=complex)[12]
    exact = expm(-1j*RAD*TIMES[-1]*h) @ x
    for window in [1, 2, len(TIMES)]:
        opts = dict(MODEL, initial=2, window=window, tol=2.e-3)
        r = nr.ic_dynamics(**opts)
        err = np.linalg.norm(exact-r['final_packet'].ravel())
        assert 1.e-12 < err <= r['truncation_bound'] <= opts['tol']
        assert r['max_norm_error'] > 1.e-12
        assert_allclose(r['norm'][-1], np.vdot(r['final_packet'], r['final_packet']).real)
        steps = sum(r['chebyshev_orders'])
        with pytest.raises(ValueError, match='max_steps'):
            nr.ic_dynamics(**opts, max_steps=steps-1)
        limited = nr.ic_dynamics(**opts, max_steps=steps)
        assert limited['chebyshev_orders'] == r['chebyshev_orders']
