"""Molecular field stability, thermodynamic derivatives and native controls."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from benchmarks import aniso_weiss as bench
from electrolites import aniso, aniso_weiss as aw


def spin(s=.5, d=0., g=2.):
    op = aniso._spin(s)
    return aniso.SpinOrbitModel.from_hamiltonian(d*op[2]**2, op, (g-aniso.GE)*op)


@pytest.mark.parametrize('zj', [-3., 0., .5])
def test_scalar_equivalence(zj):
    m = spin(1.5, -.6)
    t, b = 3.8, [.3, -.5, .12]
    std = m.response(t, b, zj=zj)
    r = aw.Weiss(m, zj).stationary(t, b)
    assert r.stability == 'stable'
    assert r.residual < 1.e-12
    assert_allclose(r.moment_mu_b, std.moment_mu_b, atol=1.e-10)
    assert_allclose(r.spin[0], std.spin, atol=1.e-10)
    assert_allclose(r.free_energy_cm, std.free_energy_cm, atol=1.e-10)
    assert_allclose(r.susceptibility_cm3_mol, std.susceptibility_cm3_mol, atol=1.e-10)


def test_quantum_axis_instability():
    # H = -d S_z^2. The |m|=1 levels carry all the longitudinal spin.
    d, j = .6, 1.3
    m = spin(1., -d)
    w = aw.Weiss.from_pairs([m, m], [(1, 0, -j)])
    r = w.critical_temperature(.1, 5.)
    e = brentq(lambda k: k-j*2/(2+np.exp(-d/k)), .01, 2.)
    assert_allclose(r.temperature, e/aniso.KB_CM)
    assert_allclose(r.largest_eigenvalue, 1.)
    v = np.array([0., 0., 1., 0., 0., -1.])
    assert_allclose(r.projector, np.outer(v, v)*.5, atol=1.e-13)
    crit = w.stationary(r.temperature)
    # The staggered soft mode does not couple to the uniform field.
    assert crit.stability == 'marginal'
    assert_allclose(crit.regular_projector, np.eye(3))
    assert_allclose(crit.susceptibility_cm3_mol[2, 2], 4*aniso.MUB_CM*aniso.MOLAR/j)
    r = w.search(r.temperature*.65)
    assert len(r.tied) == 2
    assert_allclose(r.lowest.moment_mu_b, 0., atol=1.e-13)
    assert_allclose(r.tied[0].spin, -r.tied[1].spin, atol=1.e-13)


def test_ordered_doublet_and_goldstone_modes():
    j = 2.
    w = aw.Weiss(spin(), j)
    tc = j/(4*aniso.KB_CM)
    assert_allclose(w.critical_temperature(.2, 2.).projector, np.eye(3))
    crit = w.stationary(tc)
    assert crit.stability == 'marginal'
    assert_allclose(crit.regular_projector, 0.)
    with pytest.raises(ValueError, match='soft mode'):
        _ = crit.susceptibility_cm3_mol
    with pytest.raises(ValueError, match='soft mode'):
        crit.longitudinal_cm3_mol([0., 0., 1.])
    r = w.stationary(.6*tc, spin=[0., 0., .5])
    kt = .6*tc*aniso.KB_CM
    s = brentq(lambda x: x-.5*np.tanh(j*x/(2*kt)), .1, .5)
    p = np.array([.5+s, .5-s])
    assert_allclose(r.spin[0], [0., 0., s])
    assert_allclose(r.moment_mu_b, [0., 0., -2*s])
    assert_allclose(r.entropy_kb, -p @ np.log(p))
    assert_allclose(r.internal_energy_cm, -.5*j*s*s)
    assert_allclose(r.regular_projector, np.diag([0., 0., 1.]), atol=1.e-12)
    c = (.25-s*s)/kt
    assert_allclose(r.longitudinal_cm3_mol([0., 0., 2.]), 4*c/(1-j*c)*aniso.MUB_CM*aniso.MOLAR)
    assert w.search(tc*1.1).lowest.stability == 'stable'
    zero = w.stationary(.6*tc)
    assert zero.stability == 'unstable'
    assert zero.free_energy_cm > r.free_energy_cm
    with pytest.raises(ValueError, match='unstable'):
        _ = zero.susceptibility_cm3_mol
    with pytest.raises(RuntimeError):
        w.search(.6*tc, seeds=[[0., 0., 0.]], automatic=False)


def test_ordered_easy_axis_domains_and_metastable_branch():
    w = aw.Weiss(spin(), [.1, .2, 2.])
    t = .35
    r = w.search(t)
    assert len(r.tied) == 2
    for state in r.tied:
        assert state.stability == 'stable'
        assert abs(state.moment_mu_b[2]) > .9
    pos = w.search(t, [0., 0., .02])
    neg = w.search(t, [0., 0., -.02])
    assert len(pos.tied) == len(neg.tied) == 1
    assert_allclose(pos.lowest.spin, -neg.lowest.spin)
    assert pos.lowest.moment_mu_b[2] > .9
    assert any(s.stability == 'stable' and s.moment_mu_b[2] < -.9 for s in pos.stationary)


def test_noncollinear_free_energy_derivatives_and_covariance():
    a, b = spin(1., -.9, 2.2), spin(.5, 0., 1.8)
    rot = Rotation.from_rotvec([.1, .2, -.3]).as_matrix()
    b = b.rotated(rot)
    j = np.array([[.4, -.2, .1], [.2, -.7, .5], [-.1, .1, .35]])
    k = np.diag([.1, -.2, -.5])
    w = aw.Weiss.from_pairs([a, b], [(0, 1, j), (1, 1, k)])
    t, h = 2.7, np.array([-.6, .3, .21])
    r = w.stationary(t, h)
    assert r.stability == 'stable'
    for i, axis in enumerate(np.eye(3)):
        ds = 2.e-5
        p, m = (w.stationary(t, h+x*ds*axis) for x in (1, -1))
        assert_allclose((p.moment_mu_b-m.moment_mu_b)/(2*ds)*aniso.MOLAR,
                        r.susceptibility_cm3_mol[:, i], atol=1.e-10)
        assert_allclose((m.free_energy_cm-p.free_energy_cm)/(2*ds*aniso.MUB_CM),
                        r.moment_mu_b[i], atol=1.e-10)
    entropy = (w.stationary(t-ds, h).free_energy_cm-w.stationary(t+ds, h).free_energy_cm)
    assert_allclose(entropy/(2*ds*aniso.KB_CM), r.entropy_kb)
    v = aw.Weiss.from_pairs([b.rotated(rot), a.rotated(rot)],
                            [(0, 1, rot @ j.T @ rot.T), (0, 0, rot @ k @ rot.T)])
    q = v.stationary(t, rot @ h)
    assert_allclose(q.local_moment_mu_b, r.local_moment_mu_b[::-1] @ rot.T)
    assert_allclose(q.susceptibility_cm3_mol, rot @ r.susceptibility_cm3_mol @ rot.T)
    assert_allclose(q.stability_eigenvalues, r.stability_eigenvalues)


def test_manganese_fluoride_spin_flop():
    w = bench.fluoride()
    tc = w.critical_temperature(20., 120.).temperature
    assert_allclose(tc, (2.5+1)*2*aniso.MUB_CM*(54.+.8)/(3*aniso.KB_CM))
    assert tc > 68.  # Bulk ordering temperature is overestimated.
    # Rigid sublattice limit at 2 K. Compare to the analytical
    # crossing of the collinear and canted free energies.
    bs = np.sqrt(.8*(2*54.-.8))
    assert_allclose(bench.spin_flop(), bs, rtol=2.e-6)
    assert abs(bs-9.5) < .3
    r = w.search(2., [0., 0., 8.7]).lowest
    assert abs(r.spin[0, 2]) > 2.49
    assert_allclose(r.spin[:, :2], 0., atol=1.e-10)
    r = w.search(2., [0., 0., 10.]).lowest
    assert np.linalg.norm(r.spin[0, :2]) > 2.4
    assert_allclose(r.spin[:, 2], -2.5*10./107.2, rtol=1.e-6)
    assert_allclose(r.spin[0, :2], -r.spin[1, :2], atol=1.e-10)
    assert_allclose(r.longitudinal_cm3_mol([0., 0., 1.]), 10./107.2*aniso.MOLAR, rtol=1.e-6)


def test_native_sign_grid_and_weak_feedback():
    data, _ = bench.read()
    assert len(data) == 14
    for tag in ('poly', 'single', 'dense', 'oct'):
        pos, neg, zero = (data[f'{tag}_{key}'] for key in ('pos', 'neg', 'zero'))
        x, y, z = (np.asarray(r['longitudinal']) for r in (pos, neg, zero))
        assert pos['nonconverged'] == neg['nonconverged'] == zero['nonconverged'] == 0
        assert_allclose(x[:, 0::2], y[:, 1::2], atol=1.e-6)
        assert_allclose(z[:, 0::2], z[:, 1::2], atol=1.e-6)
        assert abs(x[:, 0::2]-x[:, 1::2]).max() > .1
    assert_allclose(data['poly_pos']['powder'][0][0], .1490637314)
    assert_allclose(data['oct_pos']['powder'][0][0], .1677344586)
    assert_allclose(data['dense_pos']['powder'][0][0], .1444344385)
    results = list(bench.compare())
    assert len(results) == 12
    assert max(row[2] for row in results) < 6.e-7
    assert max(row[3] for row in results) < 1.5e-7


def test_native_critical_pole_and_strong_iteration_warnings():
    data, _ = bench.read()
    t = np.linspace(.5, 2., 7)
    for key, j in [('poly_zero', 0.), ('poly_pos', .14), ('poly_neg', -.14),
                   ('strong_neg', -1.4), ('strong_pos', 1.4)]:
        row = data[key]
        # Inverse T*chi remains well conditioned near the Curie pole.
        assert_allclose(.75029167/np.array(row['chi_t']), 1-j/(2*aniso.KB_CM*t), atol=7.e-6)
        if abs(j) < 1.:
            continue
        assert row['nonconverged'] > 0
        assert 'did NOT converge' in row['first_warning'][0]
        assert 'CONTINUE' in row['first_warning'][-1]
        w = aw.Weiss(bench.simple_model(), j)
        s = w.search(.5, [0., 0., .05]).lowest
        exact = brentq(lambda x: x-np.tanh((2*aniso.MUB_CM*.05+j*x)/aniso.KB_CM), 0., 1.)
        # Two independent doublets have m=tanh[(g mu_B B + J m)/(2 kT)].
        assert_allclose(s.moment_mu_b[2], 2.*exact)
        if j < 0.:
            assert row['powder'][0][0] > 1.8
            assert s.moment_mu_b[2] < .05
        else:
            assert row['overflow'] == 1
            assert row['chi_t'][2] < -100.
            assert w.stationary(1.).stability == 'unstable'


def test_input_contract_and_singular_spin_support():
    m = spin()
    for j in (np.nan, 1j, [[0., 1., 0.], [0., 0., 0.], [0., 0., 0.]]):
        with pytest.raises(ValueError):
            aw.Weiss(m, j)
    with pytest.raises(ValueError):
        aw.Weiss([m, m], .2)
    with pytest.raises(ValueError):
        aw.Weiss.from_pairs([m], [(0, 1, .2)])
    w = aw.Weiss(m, .5)
    for t in (0., -1., [1.], np.nan):
        with pytest.raises(ValueError):
            w.stationary(t)
    with pytest.raises(ValueError):
        w.stationary(3., spin=[1., 2.])
    with pytest.raises(ValueError):
        w.critical_temperature(3., 1.)
    with pytest.raises(ValueError):
        w.critical_temperature(1., 2.)
    with pytest.raises(ValueError):
        w.search(1., energy_tolerance_cm=-1.)
    one = aw.Weiss(spin(0.), 3.)
    assert_allclose(one.instability(1.).projector, np.zeros((3, 3)))
    assert_allclose(one.search(1.).lowest.susceptibility_cm3_mol, 0.)
    with pytest.raises(ValueError):
        aw.Weiss(aniso.SpinOrbitModel([0.], np.ones((3, 1, 1)), np.zeros((3, 1, 1))), .1).instability(2.)


def test_independent_density_matrix_minimization_with_antisymmetric_exchange():
    from scipy.optimize import minimize
    # Product of two mixed spin-1/2 density matrices rho = I/2 + s.sigma.
    # Their eigenvalues give the entropy without diagonalizing a Hamiltonian.
    kt, b = 1.7, np.array([.55, -.27, .41])
    g = np.array([1.9, 2.3])
    j = np.array([[-.42, .61, .15], [-.61, -.26, .17], [-.15, -.17, -.45]])
    models = [spin(g=x) for x in g]
    w = aw.Weiss.from_pairs(models, [(0, 1, j)])
    r = w.stationary(kt/aniso.KB_CM, b)

    def functional(flat):
        s = flat.reshape(2, 3)
        size = np.linalg.norm(s, axis=1)
        p = .5+size[:, None]*np.array([-1., 1.])
        e = (g @ s) @ b*aniso.MUB_CM-s[0] @ j @ s[1]
        return e+kt*(p*np.log(p)).sum()

    opt = minimize(functional, np.zeros(6), method='L-BFGS-B',
                   bounds=[(-.25, .25)]*6, options={'ftol': 1.e-14, 'gtol': 1.e-9})
    assert opt.success
    assert_allclose(opt.x, r.spin.ravel(), atol=2.e-7)
    assert_allclose(opt.fun, r.free_energy_cm, atol=2.e-12, rtol=0.)
    assert np.linalg.norm(np.cross(*r.spin)) > .0001
