"""Independent crossings, projector, symmetry and native ZEEM controls."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import block_diag, expm

from benchmarks.aniso_zeem import DATA, compare
from electrolites.aniso import MUB_CM, SpinOrbitModel
from electrolites.aniso_zeem import spectrum

Z = np.array([0., 0., 1.])


def crossing(d=0., coupling=0.):
    op = np.zeros((3, 2, 2))
    op[2] = np.diag([1., -1.])/MUB_CM
    return SpinOrbitModel.from_hamiltonian([[-d, coupling], [coupling, d]], np.zeros_like(op), op)


def test_crossing_exact_right_slopes_signed_repeated_and_reverse():
    grid = np.array([1., -1., 0., .4, -.1, .4])
    m = crossing()
    r = spectrum(m, grid, Z)
    assert_allclose(r.energies_cm, np.outer(abs(grid), [-1, 1]))
    assert_allclose(r.branch_energies_cm, np.outer(grid, [1, -1]))
    assert_allclose(r.branch_slopes_cm_t, np.tile([1, -1], (len(grid), 1)))
    assert_allclose(r.slopes_cm_t[2], [-1, 1])
    assert r.resolved.all() and r.refinements == 0
    reverse = spectrum(m, grid[::-1], Z)
    inverted = spectrum(m, -grid, -Z)
    assert_array_equal(reverse.branch_index[::-1], r.branch_index)
    assert_allclose(inverted.branch_energies_cm[:, ::-1], r.branch_energies_cm)
    assert_allclose(inverted.branch_slopes_cm_t[:, ::-1], -r.branch_slopes_cm_t)


@pytest.mark.parametrize('gap', [0., 1.e-8, 1.e-5, .17])
def test_offgrid_inversion_vs_avoided_crossing(gap):
    # Near-perfect overlaps on just the two endpoints can jump the gap.
    center = .214593
    m = crossing(center, gap)
    fields = np.array([0., .69])
    r = spectrum(m, fields, Z)
    assert r.refinements and r.resolved.all()
    assert np.min(r.minimum_overlap) >= .75
    e = np.hypot(center, gap)
    splitting = np.hypot(fields-center, gap) if gap else center-fields
    assert_allclose(r.branch_energies_cm, e+np.outer(splitting, [-1, 1]), atol=1.e-14)
    reverse = spectrum(m, fields[::-1], Z)
    assert_array_equal(reverse.branch_index[::-1], r.branch_index)
    if gap:
        near = spectrum(m, [center], Z)
        assert_allclose(np.diff(near.energies_cm)[0, 0], 2*gap, atol=1.e-15)
        assert_allclose(near.slopes_cm_t, 0., atol=1.e-7)
    limited = spectrum(m, fields, Z, max_refinements=0)
    assert not limited.resolved[-1].any()
    assert_allclose(limited.energies_cm, r.energies_cm)


def test_unresolved_multiplets_projector_gauge_and_clustering():
    rng = np.random.default_rng(53)
    x = rng.normal(size=(3, 4, 4))+1j*rng.normal(size=(3, 4, 4))
    a = x + x.conj().transpose(0, 2, 1)
    a[2] = np.diag([1, 1, 3, 3])
    unitary = block_diag(*(expm(1j*h) for h in (a[0, :2, :2], a[1, 2:, 2:])))
    for op in (a, unitary.conj().T @ a @ unitary):
        m = SpinOrbitModel([0., 0., 2., 2.], np.zeros_like(op), op)
        r = spectrum(m, [0., 1.], Z)
        assert not r.resolved.any()
        assert r.refinements == 0
        assert_allclose(r.minimum_overlap, 1.)
        lines = r.transitions(0)
        assert_array_equal(lines.sizes, [[2, 2]])
        assert_allclose(lines.transverse_mu_b2, [(abs(a[:2, :2, 2:])**2).sum()])
        assert_allclose(lines.gap_cm, [2.])
        assert not r.transitions(0, cluster_cm=2.1).gap_cm.size
    m = SpinOrbitModel([0., 1.e-7, 2., 2.], np.zeros_like(a), a)
    r = spectrum(m, [0.], Z)
    assert_array_equal(r.resolved, [[True, True, False, False]])
    assert len(r.transitions(0).gap_cm) == 3
    assert_allclose(r.transitions(0, cluster_cm=1.e-6).gap_cm, [2.-.5e-7])
    assert_allclose(r.energies_cm[0], m.energies_cm)


def test_spin_half_tilted_direction_polarization_and_rotation():
    s = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    m = SpinOrbitModel([0., 0.], np.zeros_like(s), s)
    n = np.array([1., -2., 3.])
    rot = expm(np.array([[0, .3, -.1], [-.3, 0., .7], [.1, -.7, 0.]]))
    for model, vec in ((m, n*1.e300), (m.rotated(rot), rot @ n)):
        r = spectrum(model, [0., .3], vec)
        assert_allclose(r.slopes_cm_t, np.tile([-MUB_CM, MUB_CM], (2, 1)))
        assert r.resolved.all()
        assert not r.transitions(0).gap_cm.size
        assert_allclose(r.transitions(1).gap_cm, [.6*MUB_CM])
        assert_allclose(r.transitions(1).unpolarized_mu_b2, [1.])


def test_complex_hellmann_feynman_and_dense_reference():
    rng = np.random.default_rng(67)
    x = rng.normal(size=(3, 5, 5))+1j*rng.normal(size=(3, 5, 5))
    m = SpinOrbitModel(np.arange(5)*.4, np.zeros_like(x), x+x.conj().transpose(0, 2, 1))
    n = np.array([.6, 0., .8])
    r = spectrum(m, [-2., 2.], n)
    assert r.refinements and r.resolved.all()
    # Independent dense sampling. This diagnostic has no true crossings.
    dense = np.array([m.levels(t*n) for t in np.linspace(-2., 2., 301)])
    assert np.min(np.diff(dense, axis=1)) > .03
    assert_allclose(r.branch_energies_cm, dense[[0, -1]])
    for b, slope in zip(r.fields_t, r.slopes_cm_t):
        h = 1.e-5
        assert_allclose(slope, (m.levels((b+h)*n)-m.levels((b-h)*n))/(2*h), atol=2.e-9)


def test_native_zeem_tables():
    records = json.loads(DATA.read_text())
    result = list(compare(records))
    assert sum(size for _, size, *_ in result) == 4750
    for name, _, e, delta, unresolved, _ in result:
        assert e < 4.5e-5 and delta < 2.1e-5 and not unresolved, name
    cases = records['cases']
    assert cases['zero']['fields'] == [1.e-4, 2., 4., 6., 8.]
    assert cases['fixed']['input'].replace(']= ', '] ') == records['manual']
    diff = np.array(cases['unit']['energies']) - np.array(cases['scaled']['energies'])
    assert_array_equal(diff[[0, 2]], 0.)  # positive rescaling
    assert np.max(abs(diff[1])) < 1.7e-6  # reversed direction


@pytest.mark.parametrize('args', [dict(ncut=1), dict(ncut=True), dict(max_depth=-1),
                                  dict(max_refinements=1.2), dict(minimum_overlap=.4),
                                  dict(fields=[[0.]]), dict(fields=[np.inf]),
                                  dict(direction=[0, 0, 0]), dict(direction='xyz')])
def test_reject(args):
    options = dict(fields=[0.], direction=Z)
    options.update(args)
    with pytest.raises(ValueError):
        spectrum(crossing(), **options)
