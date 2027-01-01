"""Virtual local excitations. Analytic limits and independent subspace alignment."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from benchmarks import aniso_virtual as bench
from electrolites import aniso, aniso_exchange, aniso_virtual as av


def spin_one(gap, doublet=True):
    # Use |+1>, |-1>, |0> or |0>, |+1>, |-1>, independent of electronic data.
    sp = np.sqrt(2.)*np.diag(np.ones(2), 1)
    op = np.array([.5*(sp+sp.T), (sp-sp.T)/2j, np.diag([1., 0., -1.])])
    order = [0, 2, 1] if doublet else [1, 0, 2]
    levels = [0., 0., gap] if doublet else [0., gap, gap]
    return aniso.Center(aniso.SpinOrbitModel(levels, op[:, order][:, :, order], op*0.), 3)


def spin_half():
    s = aniso._spin(.5)
    return aniso.Center(aniso.SpinOrbitModel([0., 0.], s, s*0.), 2)


@pytest.mark.parametrize('j', [-.38, .45])
def test_axial_dimer_tunneling(j):
    d = 15.
    sites = [spin_one(d)]*2
    edges = [(0, 1, j)]
    r = av.downfold(sites, [2, 2], edges)
    assert_allclose(r.gap_cm, d)
    assert_allclose(r.perturbation_bound_cm, 2*abs(j))
    assert_allclose(r.projected_cm, np.diag([-j, j, j, -j]))
    # The two antiparallel configurations communicate via |0,0>.
    v = np.array([0., 1., 1., 0.])
    assert_allclose(r.hamiltonian_cm-r.projected_cm, -j*j/(2*d)*np.outer(v, v))
    a = j*j/d
    assert_allclose(r.pair_tensor(0, 1).matrix_cm, np.diag([a, a, 4*j-a]), atol=1.e-13)
    # Exact lower root of the symmetric antiparallel and |0,0> block.
    exact = .5*(j+2*d-np.hypot(j-2*d, np.sqrt(8.)*j))
    assert abs(j-a-exact) < abs(j-exact)/50
    assert_allclose(r.levels_cm, np.sort([-j, -j, j, j-a]))


def test_induced_outer_interaction_via_nonmagnetic_site():
    d, left, right = 8., -.25, .4
    centers = [spin_half(), spin_one(d, doublet=False), spin_half()]
    edges = [(0, 1, left), (1, 2, right)]
    r = av.downfold(centers, [2, 1, 2], edges)
    assert_allclose(r.projected_cm, 0.)
    induced = 2*left*right/d
    assert_allclose(r.pair_tensor(0, 2).matrix_cm, np.diag([induced, induced, 0.]), atol=1.e-14)
    assert_allclose(np.trace(r.hamiltonian_cm)/4, -(left**2+right**2)/(2*d))
    assert_array_equal(r.field_t, [0., 0., 0.])
    rev = av.downfold(centers, [2, 1, 2], [(i, j, -t) for i, j, t in edges])
    s = aniso._spin(.5)
    for a in [0, 1]:
        op = left*np.kron(s[a], np.eye(2))+right*np.kron(np.eye(2), s[a])
        first = .5*(r.moment_mu_b[1, a]-rev.moment_mu_b[1, a])
        assert_allclose(first, -2*aniso.GE*op/d, atol=1.e-14)
    with pytest.raises(ValueError, match='pseudospin'):
        r.pair_tensor(0, 1)


def exact_projection(sites, edges, retained, field, dip):
    """Principal isometry via the polar factor of overlapping exact states."""
    _, models, _, h = aniso._product_hamiltonian(sites, edges, dip, 256)
    dims = tuple(c.nstates for c in sites)
    # Direct products, independent of the local-action implementation.
    obs = np.array([[np.kron(np.kron(np.eye(int(np.prod(dims[:i]))), a),
                             np.eye(int(np.prod(dims[i+1:])))) for a in m.moment]
                    for i, m in enumerate(models)])
    h += aniso.MUB_CM*np.einsum('a,saij->ij', field, obs)
    keep = np.arange(len(h)).reshape(dims)[tuple(slice(n) for n in retained)].ravel()
    levels, u = np.linalg.eigh(h)
    n = len(keep)
    a, sigma, vh = np.linalg.svd(u[keep, :n])
    assert sigma.min() > .95
    w = u[:, :n] @ vh.conj().T @ a.conj().T
    assert_allclose(w[keep], w[keep].conj().T, atol=1.e-13)
    return (w.conj().T @ h @ w, -w.conj().T @ obs @ w, levels,
            -obs[:, :, keep][:, :, :, keep])


@pytest.mark.parametrize('dims', [(2, 2), (2, 4)])
def test_cubic_scaling_including_unequal_denominators(dims):
    sites, _, _ = bench.setup(bench._models(), bench.CASES['ab44'])
    errors = []
    for scale in [1., .5, .25, .125]:
        edges = [(0, 1, -scale)]
        r = av.downfold(sites, dims, edges)
        h, m, e, m0 = exact_projection(sites, edges, dims, r.field_t, False)
        assert e[len(h)]-e[len(h)-1] >= r.guaranteed_gap_cm > 0.
        assert np.linalg.norm(r.moment_mu_b-m) < .02*np.linalg.norm(m0-m)
        errors.append([np.linalg.norm(r.projected_cm-h), np.linalg.norm(r.hamiltonian_cm-h),
                       np.linalg.norm(m0-m), np.linalg.norm(r.moment_mu_b-m)])
        assert r.second_mixing < r.first_mixing < .08
    # Halving interaction removes factors 4 and 8 in energies, 2 and 8 in moments.
    ratio = np.array(errors[:-1])/np.array(errors[1:])
    assert_allclose(ratio, [[4., 8., 2., 8.]]*3, rtol=.07)


def test_anisotropic_three_site_field_and_basis():
    models = bench._models()
    sites, _, _ = bench.setup(models, bench.CASES['ab44'])
    sites.append(replace(spin_half(), position=[10., 8., 3.]))
    sites[0] = replace(sites[0], exchange=sites[0].model.truncated(4).moment/2)
    k = aniso.exchange_tensor(-.12, dm=[.02, -.03, .04])
    edges = [(0, 1, k), (2, 1, [.07, -.11, .03])]
    dip = [(0, 2), (0, 1)]
    b = np.array([.021, -.015, .054])
    kept = (2, 2, 2)
    r = av.downfold(sites, kept, edges, field=b, dipolar=dip)
    h, m, _, m0 = exact_projection(sites, edges, kept, b, dip)
    err = np.array([np.linalg.norm(r.hamiltonian_cm-h), np.linalg.norm(r.moment_mu_b-m)])
    assert err[0] < .04*np.linalg.norm(r.projected_cm-h)
    assert err[1] < .002*np.linalg.norm(m0-m)
    # Halve all terms in V, including the inverse-cube dipolar interaction.
    far = [replace(s, position=np.asarray(s.position)*2**(1/3)) for s in sites]
    weak = [(i, j, .5*np.asarray(t)) for i, j, t in edges]
    second = av.downfold(far, kept, weak, field=b/2, dipolar=dip)
    h2, m2, _, _ = exact_projection(far, weak, kept, b/2, dip)
    ratio = err/[np.linalg.norm(second.hamiltonian_cm-h2), np.linalg.norm(second.moment_mu_b-m2)]
    assert_allclose(ratio, 8., rtol=.01)
    rotation = Rotation.from_rotvec([.3, -.15, .7]).as_matrix()
    rotated = av.downfold([s.rotated(rotation) for s in sites], kept,
                          [(i, j, rotation@aniso._tensor(t)@rotation.T) for i, j, t in edges],
                          dipolar=dip, field=rotation @ b)
    assert_allclose(r.hamiltonian_cm, rotated.hamiltonian_cm, atol=2.e-13)
    assert_allclose(np.einsum('ab,sbij->saij', rotation, r.moment_mu_b),
                    rotated.moment_mu_b, atol=2.e-13)
    centers = [replace(c, nstates=2, exchange=None if c.exchange is None
                       else c.exchange[:, :2, :2]) for c in sites]
    direct = aniso_exchange.project(*centers[:2], k, dipolar=True)
    basis = (direct.left.basis, direct.right.basis)
    total = r.pair_tensor(0, 1, bases=basis).matrix_cm
    delta = r.pair_tensor(0, 1, bases=basis, correction_only=True).matrix_cm
    assert_allclose(total-delta, direct.total.matrix_cm, atol=1.e-13)
    assert_allclose(r.pair_tensor(1, 0, bases=basis[::-1]).matrix_cm, total.T, atol=1.e-13)


def test_degenerate_basis_covariance():
    rng = np.random.default_rng(4421)
    site = spin_one(20.)
    z = rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2))
    u = np.linalg.qr(z)[0]
    w = block_diag(u, 1.)
    m = site.model
    other = replace(site, model=aniso.SpinOrbitModel(m.energies_cm, w.conj().T@m.spin@w, m.orbital))
    edge = [(0, 1, aniso.exchange_tensor(.42, dm=[.15, .26, -.14]))]
    r, s = [av.downfold([first, site], [2, 2], edge) for first in (site, other)]
    v = np.kron(u, np.eye(2))
    assert_allclose(s.hamiltonian_cm, v.conj().T @ r.hamiltonian_cm @ v, atol=1.e-14)
    assert_allclose(s.moment_mu_b, v.conj().T @ r.moment_mu_b @ v, atol=1.e-14)
    assert_allclose(s.guaranteed_gap_cm, r.guaranteed_gap_cm)


def test_no_elimination_and_quadratic_field():
    sites = [spin_one(10.)]*2
    edge = [(0, 1, -2.)]
    r = av.downfold(sites, [3, 3], edge)
    assert np.isinf(r.gap_cm) and r.first_mixing == r.second_mixing == 0.
    assert_allclose(r.hamiltonian_cm, r.projected_cm)
    full = aniso.couple(sites, edge, excited=False)
    assert_allclose(r.model().levels([.4, 0., .4]), full.levels([.4, 0., .4]), atol=1.e-12)
    # A transverse B couples the symmetric +/- pair to |0>.
    b = .1
    shift = (b*aniso.MUB_CM*aniso.GE)**2/10.
    f = av.downfold(sites, [2, 2], field=[b, 0., 0.])
    assert_allclose(f.levels_cm, [-2*shift, -shift, -shift, 0.], atol=1.e-13)
    assert_allclose(f.model().energies_cm, f.levels_cm-f.levels_cm[0], atol=1.e-14)


def test_boundary_intrusion_and_breakdown():
    models = bench._models()
    for name, keep in [('bb44', [2, 4]), ('ab44', [4, 2])]:
        sites, edges, _ = bench.setup(models, bench.CASES[name])
        with pytest.raises(ValueError, match='intruding'):
            av.downfold(sites, keep, edges)
    sites, edges, _ = bench.setup(models, bench.CASES['strong'])
    with pytest.raises(ValueError, match='no guaranteed'):
        av.downfold(sites, [2, 2], edges)
    with pytest.raises(ValueError, match='no guaranteed'):
        av.downfold(sites, [2, 2], field=[0., 20., 0.])
    for diff in [0., 1.e-5, -1.e-4]:
        with pytest.raises(ValueError, match='intruding'):
            av.downfold([spin_one(10.), spin_one(10.+diff)], [3, 2])
    with pytest.raises(ValueError, match='intruding'):
        av.downfold([spin_one(10.)]*2, [1, 2])


def test_native_expanded_bases():
    rows = json.loads(bench.DATA.read_text())
    results = list(bench.compare(rows))
    assert len(results) == 16
    assert max(e for _, e, _ in results) < 4.5e-6
    assert max(b for _, _, b in results) < 4.6e-6
    # Keeping 4 states on A and 2 on B can miss an entire low-lying group.
    e = {name: case['total'] for name, case in rows['cases'].items()}
    assert_allclose([e['ab42'][4], e['ab44'][4]], [187.55241654, 12.32239736])
    assert_allclose([e['bb24'][7], e['bb44'][7]], [14.04000567, 12.58971951])
    errors = {(name, dim): e for name, dim, e in bench.growth(rows)}
    for (name, dim), (proj, reduced, field) in errors.items():
        if name != 'bb44z':
            assert reduced < .22*proj
        assert field < .014
    large = errors['ab12', (2, 4)]
    assert_allclose(large, [.00993887, .0000592368, .0000517945], rtol=2.e-5)
    for dim in [0, 1]:
        small = [errors[f'weak_{k}', (2, 2)][dim] for k in (1, 2, 4)]
        assert_allclose(np.diff(np.log2(small)), [2+dim]*2, atol=.06)


@pytest.mark.parametrize('kept', [None, 1, [], [0, 1], [1, False], [1., 2], [4, 2], [1, 2, 3]])
def test_invalid_counts(kept):
    with pytest.raises(ValueError):
        av.downfold([spin_one(2.)]*2, kept)


def test_invalid_settings():
    sites = [spin_one(10.)]*2
    for kwargs in [dict(max_states=8), dict(field=np.ones((3, 3))), dict(field=[1j, 0, 0]),
                   dict(degeneracy_cm=-1.), dict(exchange=[(0, 1, 1j)])]:
        with pytest.raises(ValueError):
            av.downfold(sites, [2, 2], **kwargs)
    r = av.downfold(sites, [2, 2])
    for bases in [(0., 1.), (np.eye(3), np.eye(2)), (np.eye(2)*.5, None)]:
        with pytest.raises(ValueError):
            r.pair_tensor(0, 1, bases=bases)
