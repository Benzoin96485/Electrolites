"""Exact dimers, mixed derivatives, reduced states and native POLY_ANISO controls."""
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.linalg import expm, expm_frechet

from benchmarks.aniso_local import DATA, compare, field_slopes, perturbations, system
from benchmarks.aniso_zeeman import model, replay
from electrolites import aniso
from electrolites.aniso import GE, KB_CM, MOLAR, MUB_CM, Center, SpinOrbitModel
from electrolites.aniso_local import Cluster


def center(g=2.):
    spin = aniso._spin(.5)
    return Center(SpinOrbitModel([0., 0.], spin, spin*(g-GE)), 2)


@pytest.mark.parametrize('t', [.01, 2.7, 300.])
def test_singlet_triplet(t):
    gap, g = 3.7, 2.3
    c = Cluster([center(g)]*2, [(0, 1, -gap)])
    s = c.states()
    assert_array_equal(s.sizes, [1, 3])
    assert_allclose(s.energies_cm, [-.75*gap, .25*gap])
    assert_allclose(s.moment_mu_b, 0., atol=1.e-14)
    for rho in s.density:
        assert_allclose(rho, np.tile(.5*np.eye(2), (2, 1, 1)), atol=1.e-14)
    kt = KB_CM*t
    w = np.exp(-gap/kt)
    ps, pt = 1/(1+3*w), w/(1+3*w)
    r = c.response(t)
    assert_allclose(r.free_energy_cm, -.75*gap-kt*np.log(1+3*w))
    assert_allclose(r.connected[0, 1], (pt-ps)*np.eye(3)/4, atol=1.e-14)
    assert_allclose(r.correlation[1, 1], np.eye(3)/4, atol=1.e-14)
    assert_allclose(np.trace(r.exchange_gradient(0, 1)), .75*(ps-pt), atol=1.e-14)
    # Uniform susceptibility freezes out. A local field still mixes
    # singlet and triplet and gives a finite opposite-site response.
    scale = g*g*MUB_CM*MOLAR/2
    for j in (0, 1):
        pred = scale*(pt/kt+(-1)**j*(ps-pt)/gap)*np.eye(3)
        assert_allclose(r.susceptibility_cm3_mol[0, j], pred, atol=2.e-14)
    assert_allclose(r.uniform_cm3_mol[0], 2*scale*pt/kt*np.eye(3), atol=2.e-14)
    with pytest.raises(ValueError, match='degenerate'):
        c.principal_axis(2)
    with pytest.raises(ValueError, match='not unique'):
        c.principal_axis(4)


def random_site(size, keep, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6, size, size))+1j*rng.normal(size=(6, size, size))
    x = .25*(x+x.conj().swapaxes(-1, -2))
    return Center(SpinOrbitModel(np.arange(size)**2, x[:3], x[3:]), keep, rng.normal(size=3)*6)


def test_complex_dimer_frechet_and_local_perturbations():
    a, b = random_site(3, 3, 56), random_site(2, 2, 67)
    j = aniso.exchange_tensor(diagonal=[.4, .1, 1.], dm=[.2, -.7, .35])
    c = Cluster([a, b], [(0, 1, j)])
    fields = np.array([[.4, .5, -.7], [-.4, .3, .1]])
    t = 3.8
    r = c.response(t, fields)
    # Explicit Kronecker-product reference in the uncoupled basis.
    am = np.array([np.kron(x, np.eye(2)) for x in a.model.moment])
    bm = np.array([np.kron(np.eye(3), x) for x in b.model.moment])
    h = np.diag(np.add.outer(a.model.energies_cm, b.model.energies_cm).ravel()).astype(complex)
    for x, y in np.ndindex(3, 3):
        h -= j[x, y]*np.kron(a.model.spin[x], b.model.spin[y])
    h += MUB_CM*np.einsum('pa,paij->ij', fields, [am, bm])
    rho = expm(-h/(KB_CM*t))
    z = rho.trace()
    assert_allclose(r.free_energy_cm, -KB_CM*t*np.log(z), atol=1.e-12)
    for q, aop in enumerate((am, bm)):
        for axis, op in enumerate(aop):
            dh = expm_frechet(-h/(KB_CM*t), -MUB_CM*op/(KB_CM*t), compute_expm=False)
            drho = dh/z - rho*dh.trace()/z**2
            pred = -MOLAR*np.einsum('abij,ji->ab', [am, bm], drho)
            assert_allclose(r.susceptibility_cm3_mol[:, q, :, axis], pred, atol=4.e-14)
    assert_allclose(r.susceptibility_cm3_mol,
                    r.susceptibility_cm3_mol.transpose(1, 0, 3, 2), atol=1.e-14)
    for i, op in enumerate((am, bm)):
        assert_allclose(r.moment_mu_b[i], -np.einsum('aij,ji->a', op, rho)/z, atol=1.e-13)


@pytest.mark.parametrize('excited', [True, False])
def test_three_centers_projection_and_uniform_sum(excited):
    sites = [random_site(4, 2, 1), random_site(3, 3, 2), random_site(4, 2, 3)]
    sites[2].exchange = aniso._spin(.5)
    j = np.array([[.4, -.7, .8], [.2, 1., .4], [-.1, .6, .3]])
    t = 10.
    b = np.array([.4, -1., .8])
    opts = dict(dipolar=True, excited=excited)

    def make(tensor):
        return Cluster(sites, [(2, 0, tensor), (1, 2, -.3)], **opts)

    c = make(j)
    r = c.response(t, b)
    uniform = aniso.couple(sites, [(2, 0, j), (1, 2, -.3)], **opts)
    u = uniform.response(t, b)
    assert_allclose(r.moment_mu_b.sum(axis=0), u.moment_mu_b, atol=1.e-13)
    assert_allclose(r.spin.sum(axis=0), u.spin, atol=1.e-13)
    assert_allclose(r.uniform_cm3_mol.sum(axis=0), u.susceptibility_cm3_mol, atol=1.e-13)
    assert_allclose(r.free_energy_cm, u.free_energy_cm + np.linalg.eigvalsh(c.h0_cm)[0])
    assert_allclose(r.exchange_gradient(0, 2), r.exchange_gradient(2, 0).T, atol=1.e-14)
    assert_allclose(r.moment_mu_b, -r.orbital-GE*r.spin, atol=1.e-13)
    for x, y in np.ndindex(3, 3):
        step = np.zeros((3, 3))
        step[x, y] = 2.e-5
        df = make(j+step).response(t, b).free_energy_cm-make(j-step).response(t, b).free_energy_cm
        assert_allclose(r.exchange_gradient(2, 0)[x, y], df/(4.e-5), atol=3.e-9)
    for i in range(3):
        local = np.zeros((3, 3))
        local[i, i] = 1.e-5
        d = c.response(t, b+local).free_energy_cm-c.response(t, b-local).free_energy_cm
        assert_allclose(r.moment_mu_b[i, i], -d/(2.e-5*MUB_CM), atol=3.e-9)


def test_gauge_covariance_and_cluster_average():
    # Rotate local degenerate bases without rotating the laboratory frame.
    a, b = center(2.1), center(2.4)
    u = expm(1j*aniso._spin(.5)[0]*.6)
    new = Center(SpinOrbitModel([0., 0.], u.conj().T @ a.model.spin @ u,
                                u.conj().T @ a.model.orbital @ u), 2)
    pair = [(0, 1, [.8, .3, -.4])]
    c = Cluster([a, b], pair)
    d = Cluster([new, b], pair)
    direction = [1., 2., -3.]
    x, y = c.states(direction), d.states(direction)
    assert_allclose(x.moment_mu_b, y.moment_mu_b, atol=1.e-13)
    assert_allclose(u.conj().T @ x.density[0] @ u, y.density[0], atol=1.e-13)
    assert_allclose(x.populations[0].sum(axis=1), 1.)
    assert_allclose(c.response(5., direction).connected, d.response(5., direction).connected,
                    atol=1.e-13)
    s = d.states(direction, tol_cm=100.)
    assert_array_equal(s.sizes, [4])
    assert_allclose(s.moment_mu_b, 0., atol=1.e-14)
    assert_allclose(s.density[0][0], .5*np.eye(2), atol=1.e-14)


def test_real_pair_zero_and_finite_site_field_derivatives():
    archive, co = replay()
    row = json.loads(DATA.read_text())['cases']['p_af']
    c = system(row, [model(co), model(archive['cobalt'])])
    n = c.principal_axis()
    assert_allclose(n, [.432051, .471066, .769044], atol=5.e-7)
    # Nondegenerate zero-field roots have tiny moments in these rounded files.
    zero = c.states()
    assert max(abs(zero.moment_mu_b).ravel()) < 1.1e-5
    probe = c.states(.01*n)
    assert_allclose(probe.moment_mu_b[0, 0, 2], 4.41275, atol=5.e-6)
    assert_allclose(probe.moment_mu_b, -c.states(-.01*n).moment_mu_b, atol=2.e-5)
    for field in (np.zeros(3), .01*n):
        step = np.zeros((2, 3))
        step[0, 2] = 1.e-7
        diff = (c.states(field+step).energies_cm-c.states(field-step).energies_cm)/(2.e-7)
        assert_allclose(-diff/MUB_CM, c.states(field).moment_mu_b[:, 0, 2], atol=2.e-7)
    u = np.linalg.eigh(c.h0_cm)[1]
    mz = -np.kron(model(co).moment[2, :2, :2], np.eye(2))
    rms = np.linalg.norm(mz @ u[:, 0])
    peak = np.linalg.eigvalsh(u[:, :2].conj().T @ mz @ u[:, :2])[-1]
    assert rms > 5.3 and peak > 5.3


def test_native_tables_and_parameter_perturbations():
    saved = json.loads(DATA.read_text())
    stats = dict(compare(saved))
    assert len(saved['cases']) == 37 and len(stats) == 16
    assert sum(x['count'] for x in stats.values()) == 1632
    for name, x in stats.items():
        assert x['energy'] < 2.3e-7 and x['residual'] < 1.6e-7, name
        assert x['population'] < 5.2e-9 and x.get('axis', 0) < 4.5e-7, name
        assert x['probe_m'] < 5.6e-6 and x['probe_all'] < 6.1e-6, name
        assert x['ge'] < 1.8e-5 and x['zero_vs_ref'] > .5, name
        assert x.get('zero_check', 0) < 1.8e-7, name
        assert x.get('zeeman', 0) < 1.71e-5 and x.get('mvec', 0) < 7.3e-6, name
    assert stats['low']['label'] > .0032
    assert max(dict(perturbations(saved)).values()) < 2.6e-6
    slopes = list(field_slopes(saved))
    assert sum(size for _, size, _ in slopes) == 40
    assert max(err for _, _, err in slopes) < 1.1e-5
    cases = saved['cases']
    for key in ('p_g', 'p_g4', 'p_nozeem'):
        assert cases[key]['moments'] == cases['p_af']['moments']
    assert cases['p_lin9']['status'] == cases['p_diag']['status'] == 2
    assert cases['mixed_sym']['status'] == 128 and cases['mixed_sym_fix']['status'] == 0


@pytest.mark.parametrize('what', ['field', 'inf', 't', 'negative', 'axis', 'pair', 'size'])
def test_invalid(what):
    c = Cluster([center(), center()])
    with pytest.raises(ValueError):
        if what == 'field':
            c.states(np.ones((3, 3)))
        elif what == 'inf':
            c.states([0., 0., np.inf])
        elif what == 't':
            c.response(0.)
        elif what == 'negative':
            c.states(tol_cm=-1.)
        elif what == 'axis':
            c.principal_axis(1)
        elif what == 'pair':
            c.response(1.).exchange_gradient(0, 0)
        else:
            Cluster([center(), center()], max_states=2)
