"""Equivalent centers, polar positions, axial moments and selected dipole pairs."""
from functools import reduce
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.aniso_symmetry import CASES, DATA, ERRORS, _models, compare, direct, setup
from electrolites import aniso, aniso_data
from electrolites.aniso import Center, SpinOrbitModel, symmetry_centers
from electrolites.aniso_local import Cluster

EYE = np.eye(3)
C4 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
REFLECTION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., 1.]])


def site(position, s=.5, g=2., q=None):
    a = aniso._spin(s)
    orbital = (np.broadcast_to(g, 3)-aniso.GE)[:, None, None]*a
    return Center(SpinOrbitModel(np.zeros(a.shape[1]), a, orbital), a.shape[1], position, q)


def transform(r, a):
    return np.einsum('ij,jab->iab', r, a)


def test_positions_axial_spin_custom_exchange_and_type_order():
    center = np.array([2.3, -4., .9])
    x = np.array([1.1, -2.3, 5.7])
    a = site(center+x, g=[1., 2., 3.], q=transform(np.diag([.1, .3, .6]), aniso._spin(.5)))
    b = site(None, s=1.)
    ops = np.stack([EYE, -EYE, REFLECTION, C4])
    expanded = symmetry_centers([a, b], [ops, EYE], origin=center)
    assert [c.nstates for c in expanded] == [2, 2, 2, 2, 3]
    assert expanded[-1].position is None
    for r, c in zip(ops, expanded[:4]):
        assert_allclose(c.position, center+r @ x)
        axial = np.linalg.det(r)*r
        assert_allclose(c.model.moment, transform(axial, a.model.moment))
        assert_allclose(c.exchange, transform(axial, a.exchange))
        sx, sy, sz = c.model.spin
        assert_allclose(sx @ sy-sy @ sx, 1j*sz, atol=1.e-14)
    assert_array_equal(a.model.spin, expanded[1].model.spin)
    assert_allclose(expanded[1].position, center-x)
    assert_allclose(expanded[2].model.spin, a.rotated(-REFLECTION).model.spin)
    assert_allclose(a.rotated(C4, origin=center).rotated(C4.T, origin=center).position, a.position)


def test_global_rotation_with_nonsymmetric_tensor_and_disjoint_dipoles():
    rng = np.random.default_rng(72)
    sites = [site(rng.normal(size=3), g=rng.uniform(.9, 3., 3)) for _ in range(4)]
    j = rng.normal(size=(3, 3))
    h = aniso.couple(sites, [(0, 1, j)], dipolar=[(2, 3), (1, 2)])
    b = np.array([.1, .7, 1.4])
    for r in (C4, REFLECTION, -Rotation.random(random_state=381).as_matrix()):
        transformed = [c.rotated(r) for c in sites]
        other = aniso.couple(transformed, [(0, 1, r @ j @ r.T)], dipolar=[(2, 3), (1, 2)])
        assert_allclose(h.levels(b), other.levels(np.linalg.det(r)*r @ b), atol=1.e-12)


@pytest.mark.parametrize('choice,selected', [(True, [(0, 1), (1, 2), (0, 2)]),
                                              ('exchange', [(0, 1), (1, 2)]),
                                              ([(2, 0)], [(0, 2)]), (False, [])])
def test_direct_kronecker_product_and_zero_exchange_edge(choice, selected):
    sites = [site([1., 4., .5], g=[1., 2., 4.]), site([2., .3, .7], s=1.), site([-.1, .4, -2.])]
    edges = [(1, 0, -.3), (1, 2, 0.)]
    dims = [c.nstates for c in sites]

    def product(i, j, a, b):
        return reduce(np.kron, [a if k == i else b if k == j else np.eye(n) for k, n in enumerate(dims)])

    h = .3*sum(product(1, 0, x, y) for x, y in zip(sites[1].model.spin, sites[0].model.spin))
    for i, j in selected:
        r = np.subtract(sites[i].position, sites[j].position)
        d = np.linalg.norm(r)
        a, b = sites[i].model.moment, sites[j].model.moment
        na, nb = [np.einsum('i,ijk->jk', r/d, q) for q in (a, b)]
        op = sum(product(i, j, x, y) for x, y in zip(a, b))
        h += aniso.DIPOLAR/d**3*(op-3*product(i, j, na, nb))
    cluster = Cluster(sites, edges, dipolar=choice)
    assert_allclose(cluster.h0_cm, h, atol=1.e-14)
    levels = np.linalg.eigvalsh(h)
    coupled = aniso.couple(sites, iter(edges), dipolar=choice)
    assert_allclose(coupled.energies_cm, levels-levels[0], atol=1.e-13)


def test_dipole_selectors_reused_across_fit_iterations():
    sites = [site([0., 0., 0.]), site([2., 1., 0.]), site(None)]
    temps = np.array([1.2, 2.3, 4.1, 7.4, 11.5])
    y = aniso.couple(sites, [(0, 1, -.67)], dipolar='exchange').chi_t(temps)
    fit = aniso.fit_lines(iter(sites), [(0, 1, 0)], temps, y, [-.9], dipolar=iter([(1, 0)]))
    assert_allclose(fit.couplings_cm, [-.67], atol=1.e-8, rtol=0.)
    data = [aniso_data.Measurements('chi_t', temps, y, sigma=1.)]
    other = aniso_data.fit_lines(sites, [(0, 1, 0)], data, [-.9], dipolar=iter([(0, 1)]))
    assert_allclose(other.parameters, [-.67], atol=1.e-8, rtol=0.)
    with pytest.raises(ValueError, match='positions'):
        aniso.couple(sites, dipolar=True)


def test_native_pair_and_symmetry_tables():
    saved = json.loads(DATA.read_text())
    assert set(saved['cases']) == set(CASES)
    assert len(saved['cases']) == 52
    count = np.zeros((2, 5), int)
    for name, physical, diagnostic in compare(saved):
        row = saved['cases'][name]
        improper = physical is not diagnostic
        assert row['status'] == 0
        assert diagnostic['lines'] < 4.4e-7
        assert diagnostic['total'] < 1.55e-5 and diagnostic['zeeman'] < 4.83e-5, name
        assert diagnostic['J'] < 3.e-9 and diagnostic.get('D', 0.) < 2.05e-5, name
        assert diagnostic.get('dipolar', 0.) < 1.55e-5
        assert physical.get('xyz', 0.) < 2.e-14 and physical['g'] < 5.1e-6
        assert physical['axes'] < 7.e-6
        if improper:
            assert physical['J'] > .01, name
        if name == 'tetra_ordered':
            assert physical['listed'] > .22 and physical['total'] < 1.2e-6
        if name == 'b_open':
            assert physical['listed'] > .017 and physical['total'] < 6.1e-8
        if name == 'iso_inv':
            assert_allclose(physical['total'], .875)
            assert diagnostic['total'] < 1.e-14
        lines = sum(tag.startswith('LINES') for _, _, tag, _ in row['matrices'])
        count[int(improper)] += [1, len(row['total']), np.size(row['zeeman']), lines, len(row['matrices'])-lines]
    assert_array_equal(count, [[30, 292, 3504, 52, 55], [20, 224, 2688, 36, 42]])


def test_table_only_checks_and_zero_exchange_controls():
    saved = json.loads(DATA.read_text())
    errors = dict(direct(saved))
    assert errors.pop('trace_squared_listed_error') > .0302
    assert max(errors.values()) < 8.e-13
    rows = saved['cases']
    for first, second in [('b_open', 'b_zero'), ('b_open', 'b_translated'),
                          ('three_open', 'three_zero'), ('three_lin3', 'three_zero_lin3'),
                          ('tetra_ordered', 'tetra_full_ordered')]:
        for key in ('lines', 'dipolar', 'total', 'zeeman'):
            assert_allclose(rows[first][key], rows[second][key], atol=2.e-12, rtol=0.)
    assert_allclose(rows['b_wide']['dipolar'], np.array(rows['b_open']['dipolar'])/8, atol=1.e-12)
    for name, message in ERRORS.items():
        assert rows[name]['status'] == 0 and rows[name]['error'] == message
    assert rows['three_reversed']['input'].replace(' 3 1 0.4', ' 1 3 0.4') == rows['three_open']['input']
    manual = rows['manual_2']['input'].replace('2.1 2.1 2.1', '2.1 2.1 2.1 0.0 0.0')
    assert manual.replace('2.0 2.0 2.0', '2.0 2.0 2.0 0.0 0.0') == rows['manual_2_fixed']['input']


def test_native_row_vector_mapping_and_inversion_with_explicit_sites():
    rows = json.loads(DATA.read_text())['cases']
    models = _models()
    for name in ('d_c3', 'd_c4', 'd_c3_transpose', 'd_c4_inv'):
        sites, _, _ = setup(rows[name], models)
        active, _, _ = setup(rows[name], models, convention='active')
        x = np.array(rows[name]['xyz'][1])/aniso.nist.BOHR
        assert_allclose(sites[1].position, x)
        assert np.linalg.norm(active[1].position-x) > .5
    for prefix in ('d_', 'iso_d_'):
        def solve(tag):
            sites, edges, dip = setup(rows[prefix+tag], models)
            return Cluster(sites, edges, dipolar=dip).h0_cm
        assert_allclose(solve('inv'), solve('explicit'), atol=1.e-14)


@pytest.mark.parametrize('dipolar', ['all', [(-1, 1)], [(0, 2)], [(0, 0)], [(0, True)],
                                     [(0, 1), (1, 0)], [(0, 1, 2)], 3])
def test_invalid_pair_selector(dipolar):
    with pytest.raises(ValueError, match='dipolar'):
        aniso.couple([site([0., 0., 0.]), site([1., 0., 0.])], dipolar=dipolar)


def test_invalid_rotations_and_positions():
    a = site([1., 0., 1.])
    for groups in ([], [[]], [[2*EYE]], [[1j*EYE]], [[np.zeros((2, 2))]]):
        with pytest.raises(ValueError):
            symmetry_centers([a], groups)
    with pytest.raises(ValueError, match='convention'):
        symmetry_centers([a], [EYE], convention='other')
    with pytest.raises(ValueError, match='positions'):
        a.rotated(EYE, origin=[0., np.nan, 0.])
    with pytest.raises(ValueError, match='distinct'):
        aniso.couple([a, a], dipolar=True)
