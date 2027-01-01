"""Full Pauli integrals, stationary spinors, observable derivatives and stability."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, lib

from benchmarks import x2c_coulomb as ref
from benchmarks import x2c_spinor as bench
from electrolites import x2c_spinor as sp
from electrolites._spinor_newton import Rotations, _trust


def test_independent_spherical_spinor_tensor():
    row = bench.integrals(ref.cluster())
    assert max(row['h'], row['overlap'], row['maximum']) < 5.e-12


@pytest.mark.parametrize('label', ['cluster', 'pair', 'one'])
def test_decoupling(label):
    m = bench.molecule(label)
    x = sp.solve(m, light_speed=12.)
    assert x.backend == 'cpu'
    assert x.paired == (label == 'pair')
    assert x.projection_error < 1.e-8 and x.gap > 260.
    s = np.kron(np.eye(2), m.intor_symmetric('int1e_ovlp'))
    t = np.kron(np.eye(2), 2*m.intor_symmetric('int1e_kin'))
    metric = np.block([[s, s*0.], [s*0., t]])
    d, c = x.density, x.mo_coeff
    assert_allclose(c.conj().T@s@c, np.eye(len(c)), atol=2.e-11)
    assert_allclose(x.fock@c, s@c*x.mo_energy, atol=2.e-10)
    assert_allclose(d, (c*x.mo_occ)@c.conj().T, atol=1.e-7)
    assert_allclose(np.trace(d@s), m.nelectron, atol=1.e-11)
    assert_allclose(x.project(metric), s, atol=2.e-11)
    assert_allclose(d@s@d, d, atol=5.e-12)
    assert_allclose(x.rkb_density@metric@x.rkb_density, x.rkb_density, atol=5.e-12)
    assert_allclose(.5*np.trace(d@(x.hcore+x.fock))+x.e_nuclear, x.e_tot,
                    rtol=0., atol=2.e-10)
    if x.paired:
        assert x.time_reversal_error < 1.e-11
        assert_allclose(x.mo_energy[::2], x.mo_energy[1::2], rtol=0., atol=1.e-10)
        assert_allclose(sp.time_reversal(x.rkb_density, components=4), x.rkb_density,
                        atol=1.e-11)
    else:
        assert x.time_reversal_error > .05
    if m.nelectron == 1:
        assert abs(x.e_two) < 1.e-12
        assert_allclose(x.gradient(components=True).interaction, 0., atol=1.e-12)


def test_batch_against_unbatched_and_partner():
    x = sp.solve(bench.molecule('pair'), light_speed=12.)
    s = x._system
    rng = np.random.default_rng(8)
    d = rng.normal(size=(3, 2*s.m, 2*s.m)) + 1j*rng.normal(size=(3, 2*s.m, 2*s.m))
    d += d.conj().swapaxes(1, 2)
    v = s.potential(d)
    for a, b in zip(d, v, strict=True):
        assert_allclose(s.potential(a), b, rtol=0., atol=2.e-12)
        assert_allclose(s.potential(sp.time_reversal(a, components=4)),
                        sp.time_reversal(b, components=4), rtol=0., atol=2.e-12)
    assert_allclose(v, v.conj().swapaxes(1, 2), rtol=0., atol=1.e-12)


def test_pyscf_dhf_complete_rkb():
    for label in ('cluster', 'lih'):
        row = bench.matched(label)
        assert row['converged'] and row['difference'] < 2.e-10
        assert row['grad_difference'] < 2.e-8
    # Check the metric without asserting a particular upstream default.
    m = bench.molecule('ph2')
    s = bench.scf.dhf.get_ovlp(m)
    c = bench.full_rkb(s)
    assert_allclose(c.conj().T@s@c, np.eye(len(s)), atol=2.e-10)
    assert np.linalg.eigvalsh(s)[0] < 1.e-6


@pytest.mark.parametrize('label', ['pair', 'one', 'cluster'])
def test_field_and_pulay(label):
    row = bench.finite(label, directional=True)
    assert row['nscf'] == 16
    assert max(row[k] for k in ('error', 'electric', 'torque', 'force')) < 3.e-8


def test_multipoles_and_rotation():
    m = bench.molecule('pair')
    origin = ref.ORIGIN
    q = np.linalg.qr(np.random.default_rng(39).normal(size=(3, 3)))[0]
    r = m.set_geom_(m.atom_coords() @ q, unit='Bohr', inplace=False)
    f = ref.DIRECTION*.01
    opts = dict(light_speed=12., conv_tol=1.e-13, conv_tol_grad=2.e-10)
    x = sp.solve(m, field=f, origin=origin, **opts)
    y = sp.solve(r, field=f @ q, origin=origin @ q, **opts)
    assert bench.efg_fd(x)['error'] < 3.e-8
    assert_allclose(y.e_tot, x.e_tot, rtol=0., atol=2.e-11)
    assert_allclose(y.dipole(), x.dipole()@q, atol=2.e-8, rtol=0.)
    assert_allclose(y.gradient([2, 0]), x.gradient()[[2, 0]]@q, atol=2.e-8, rtol=0.)
    direct = x.gradient(translation=False, components=True)
    tr = x.gradient([2, 0, 1], components=True)
    assert_allclose(tr.interaction, direct.interaction[[2, 0, 1]], rtol=0., atol=5.e-13)
    assert_allclose(y.efg([0])[0]['V'], q.T@x.efg([0])[0]['V']@q, rtol=0., atol=2.e-8)


def test_charged_origin_and_partner():
    m = ref.cluster()
    f = ref.DIRECTION*.01
    opts = dict(light_speed=12., field=f, conv_tol_grad=1.e-9, conv_tol=1.e-12)
    x = sp.solve(m, origin=ref.ORIGIN, **opts)
    y = sp.solve(m, dm0=sp.time_reversal(x.density), **opts)
    assert_allclose(y.e_tot-x.e_tot, -m.charge*(ref.ORIGIN @ f), atol=2.e-11, rtol=0.)
    assert_allclose(y.dipole(), x.dipole()+m.charge*ref.ORIGIN, atol=2.e-8, rtol=0.)
    assert_allclose(y.gradient(), x.gradient(), atol=2.e-8, rtol=0.)
    assert_allclose(sp.time_reversal(sp.time_reversal(x.density)), x.density)


def test_spinor_rotation_energy_hessian():
    x = sp.solve(bench.molecule('pair'), light_speed=12.)
    s = x._system
    inv = np.linalg.inv(s.ao)
    dm = inv@x.rkb_density@inv.T
    rot = Rotations(s, dm, s.h+s.potential(dm))
    rng = np.random.default_rng(45)
    z = rng.normal(size=rot.g.shape)+1j*rng.normal(size=rot.g.shape)
    z /= np.linalg.norm(z)

    def energy(t):
        w = rot.o+t*(rot.v@z)
        d = w@np.linalg.solve(w.conj().T@w, w.conj().T)
        return np.trace((s.h+.5*s.potential(d))@d).real

    def curvature(h):
        return (energy(h)+energy(-h)-2*energy(0.))/(2*h*h)

    numerical = (4*curvature(.001)-curvature(.002))/3
    assert_allclose(numerical, np.vdot(z, rot.action(z)).real, rtol=0., atol=3.e-8)


def test_local_minmax_and_axes():
    m = ref.cluster()
    kw = dict(light_speed=12., field=(.01, -.02, .02),
              conv_tol=1.e-13, conv_tol_grad=2.e-10)
    scan = sp.scan_axes(m, axes=[[2, 0, 0], [0, 0, 5]], **kw)
    assert_allclose(scan['axes'], np.eye(3)[[0, 2]])
    x, z = scan['states']
    assert scan['lowest'] is x and abs(z.e_tot-x.e_tot-6.187e-9) < 1.e-11
    assert z.newton_steps > 0
    a = x.stability()
    assert a['unstable'] == 0 and a['fixed'][0] < -1.e-9
    assert a['largest_negative'] < -250. and a['symmetry_error'] < 1.e-10
    assert x.stabilize()['state'] is x
    assert z.stability()['unstable'] == 1
    with pytest.raises(RuntimeError, match='converge'):
        z.stabilize(max_cycle=1, conv_tol_grad=1.e-11)
    out = z.stabilize(conv_tol_grad=2.e-10)
    assert out['curvature']['unstable'] == 0
    assert_allclose(out['state'].e_tot, x.e_tot, rtol=0., atol=3.e-12)
    assert np.max(np.diff([s['energy'] for s in out['history']])) < 1.e-12
    assert_allclose(out['state'].gradient(), x.gradient(), rtol=0., atol=2.e-9)


def test_saddle_trust_step():
    e = np.array([-1., -1., 3.])
    g = np.array([0., 0., .8])
    t = _trust(e, g, .5)
    assert_allclose(np.linalg.norm(t), .5)
    assert_allclose((e+1)*t, -g)
    g[1] = 1.7
    z = _trust(e, g, .5)
    assert_allclose(np.linalg.norm(z), .5)
    assert_allclose((e-e[1]-g[1]/z[1])*z, -g, atol=1.e-13)


def test_filled_positive_space():
    m = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    x = sp.solve(m, dm0=np.ones((1, 1)))
    assert not len(x.stability()['electronic'])
    assert x.stabilize()['state'] is x
    assert_allclose(x.gradient(), 0., atol=1.e-14)
    assert x.gap > 1.9*lib.param.LIGHT_SPEED**2


def test_guards():
    m = ref.cluster()
    for k in (dict(max_cycle=False), dict(conv_tol=np.nan), dict(paired=True),
              dict(conv_tol_grad=-1.), dict(dm0=np.eye(m.nao)), dict(dm0=np.zeros((1, 3)))):
        with pytest.raises(ValueError):
            sp.solve(m, **k)
    with pytest.raises(TypeError):
        sp.solve(m, newton=1)
    with pytest.raises(RuntimeError, match='converge'):
        sp.solve(m, max_cycle=1)
    with pytest.raises(MemoryError):
        sp.solve(m, max_memory=.001)
    with pytest.raises(ValueError):
        sp.solve(bench.molecule('pair'), dm0=np.stack((np.eye(m.nao), np.zeros((m.nao, m.nao)))))
    for a in ([], [[0., 0., 0.]], [[1., 0.]], [[1., np.inf, 1.]]):
        with pytest.raises(ValueError):
            sp.scan_axes(m, axes=a)
    with pytest.raises(ValueError, match='nonzero spin'):
        sp.scan_axes(bench.molecule('pair'))
    for a in ([], np.eye(1), np.eye(3), np.ones((2, 3))):
        with pytest.raises(ValueError):
            sp.time_reversal(a)
    with pytest.raises(ValueError):
        sp.time_reversal(np.eye(4), components=2.)
    x = sp.solve(m)
    with pytest.raises(ValueError):
        x.project(x.fock)
    with pytest.raises(ValueError):
        x.gradient([m.natm])
    with pytest.raises(TypeError):
        x.gradient(translation=1)
    with pytest.raises(MemoryError):
        x.stability(max_memory=.001)
    with pytest.raises(ValueError):
        x.stabilize(max_cycle=0)
    x.mol._env[-1] += .05
    with pytest.raises(ValueError, match='changed'):
        x.dipole()


def test_exactly_degenerate_canonical_pair():
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    x = sp.solve(mol)
    s = x._system
    # The field-free one-body Hamiltonian alone has an exact Kramers pair.
    d = s.guess(np.array([[.5, -.5j], [.5j, .5]]), False)
    _, p, _ = s.canonical(s.h, d)
    assert_allclose(p[:, :1]@p[:, :1].conj().T, d, rtol=0., atol=2.e-12)


@pytest.mark.parametrize('reverse', [False, True])
def test_asymmetric_saddle(monkeypatch, reverse):
    from benchmarks.spinor_london import system
    from electrolites import _spinor_newton as newton

    seed = sp.solve(system('li'), light_speed=16., conv_tol=1.e-13, conv_tol_grad=5.e-13)
    if reverse:
        def reflect(e, g, radius):
            y = _trust(e, g, radius)
            if e[0] < 0. and np.linalg.norm(g) < 1.e-10:
                y[0] *= -1.
            return y
        monkeypatch.setattr(newton, '_trust', reflect)
    out = seed.stabilize(conv_tol_grad=5.e-12)
    first, second = out['history'][:2]
    assert first['unstable'] == 1
    assert_allclose(first['trial_changes'], [-.0031962024764, -.0025205368274], rtol=0., atol=2.e-11)
    assert_allclose(second['energy']-seed.e_tot, first['trial_changes'][0], rtol=0., atol=1.e-13)
    assert_allclose(out['state'].e_tot, -8.10083994482737, rtol=0., atol=2.e-12)
    assert out['curvature']['unstable'] == 0
    assert out['curvature']['electronic'][0] > 5.e-9
    assert out['state'].residual < 5.e-12


def test_one_unconverged_saddle_trial(monkeypatch):
    from benchmarks.spinor_london import system
    from electrolites import _spinor_newton as newton

    seed = sp.solve(system('li'), light_speed=16., conv_tol=1.e-13, conv_tol_grad=5.e-13)
    trial = newton._trial
    calls = 0

    def skip_first(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise newton._InnerConvergenceError()
        return trial(*args)

    monkeypatch.setattr(newton, '_trial', skip_first)
    out = seed.stabilize(conv_tol_grad=5.e-12)
    first = out['history'][0]
    assert first['failed_trials'] == 1 and len(first['trial_changes']) == 1
    assert out['state'].e_tot < seed.e_tot and out['curvature']['unstable'] == 0
