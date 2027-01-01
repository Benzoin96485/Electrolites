"""RHF EOM-CCSD(2) derivatives in two- and three-dimensional root spaces."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf

from benchmarks import eom_ccsd2_degenerate as bench
from benchmarks import eom_ccsd2_degenerate_orca as orca
from benchmarks.eom_ccsd2_grad import FIELD, direction, perturbation
from benchmarks.eom_degenerate import geometry
from electrolites import eom_ccsd2_degenerate as deg
from electrolites import eom_ccsd2_grad as scalar


@pytest.fixture(scope='module')
def nh3():
    return scf.RHF(geometry('nh3')).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)


@pytest.mark.parametrize('sector', ['IP', 'EA', 'EE'])
def test_simultaneous_tangents_and_change_of_basis(nh3, sector):
    opts = dict(frozen=1, backend='cpu')
    r = deg.kernel(nh3, [1, 2], sector, **opts)
    s = bench.mix(2)
    mixed = deg.kernel(nh3, [1, 2], sector, basis=s, **opts)
    centroid = scalar.kernel(nh3, sector, 1, group_degenerate=True, **opts)
    for x in (r, mixed):
        assert x.spread < 1.e-10 and x.block_residual < 1.e-8 and x.gap > 1.e-3
        assert_allclose(x.mean_gradient, centroid.gradient, atol=2.e-9, rtol=0.)
        assert_allclose(x.mean_dm1, centroid.dm1, atol=2.e-9, rtol=0.)
        assert_allclose(x.mean_dipole, centroid.dipole, atol=2.e-9, rtol=0.)
        assert_allclose(x.left @ x.right.T, np.eye(2), atol=1.e-10)
        count = nh3.mol.nelectron+{'IP': -1, 'EA': 1, 'EE': 0}[sector]
        assert_allclose(np.einsum('ijpq,pq->ij', x.dm1_matrix, nh3.get_ovlp()),
                        np.eye(2)*count, atol=1.e-9, rtol=0.)
    t = r.left @ mixed.right.T
    assert np.linalg.cond(t) > 1.3
    for attr in ('dm1_matrix', 'gradient_matrix', 'dipole_matrix', 'difference_dm1_matrix',
                 'relative_gradient_matrix', 'relative_dipole_matrix'):
        expected = np.einsum('ia,ab...,bj->ij...', np.linalg.inv(t), getattr(r, attr), t)
        assert_allclose(getattr(mixed, attr), expected, atol=2.e-9, rtol=0.)
    assert abs(mixed.gradient_matrix[1, 0]-mixed.gradient_matrix[0, 1]).max() > 1.e-3
    d, f, a = direction(nh3.mol), FIELD, .02*perturbation(nh3.mol)
    for relative in (False, True):
        kw = dict(direction=d, field=f, potential=a, relative=relative)
        expected = r.slopes(**kw)
        assert_allclose(mixed.slopes(**kw), expected, atol=1.e-9)
        assert_allclose(mixed.branch_gradients(**kw), r.branch_gradients(**kw), atol=2.e-9)
        assert_allclose(r.slopes(-d, field=-f, potential=-a, relative=relative),
                        -expected[::-1], atol=1.e-9)
        branches = mixed.branches(**kw)
        assert_allclose(sum(x.projector for x in branches), np.eye(2), atol=1.e-10)
        for b in branches:
            assert b.multiplicity == 1
            assert_allclose(b.projector @ b.projector, b.projector, atol=1.e-10)
            assert_allclose(np.sum(b.gradient*d)-b.dipole @ f+np.sum(b.dm1*a),
                            b.slope, atol=2.e-10)
    slopes, axes = mixed.branching_plane()
    assert_allclose(np.linalg.norm(slopes*np.einsum('kax,ax->k', axes, d)),
                    np.ptp(mixed.slopes(d)), atol=1.e-10)
    with pytest.raises(ValueError, match='split all'):
        r.branches(np.ones_like(d))
    branch, = r.branches(np.ones_like(d), group_degenerate=True)
    assert branch.multiplicity == 2
    assert_allclose(branch.gradient, r.mean_gradient, atol=1.e-10)


def test_field_only_and_origin(nh3):
    opts = dict(indices=[1, 2], sector='IP', frozen=1, backend='cpu', gradient=False)
    x = np.array([1.2, .3, -2.])
    a = deg.kernel(nh3, **opts)
    # Degenerate right vectors need not agree between two independent
    # solves. Exercise a non-orthogonal basis even for deterministic BLAS.
    b = deg.kernel(nh3, origin=x, basis=bench.mix(2), **opts)
    assert a.mean_gradient is a.relative_gradient_matrix is a.gradient_matrix is None
    s = a.left @ b.right.T
    assert_allclose(b.right, s.T @ a.right, atol=1.e-9, rtol=0.)
    assert_allclose(a.left, s @ b.left, atol=1.e-9, rtol=0.)
    original = np.einsum('ia,abx,bj->ijx', np.linalg.inv(s), a.field_derivative_matrix, s)
    assert_allclose(b.field_derivative_matrix-original,
                    np.eye(2)[:, :, None]*x, atol=1.e-9, rtol=0.)
    assert_allclose(b.slopes(field=FIELD)-a.slopes(field=FIELD),
                    x @ FIELD, atol=1.e-9)
    with pytest.raises(ValueError, match='gradient=True'):
        b.slopes(direction=np.zeros((4, 3)))
    with pytest.raises(ValueError, match='gradient=True'):
        b.branching_plane()
    with pytest.raises(ValueError, match='symmetric'):
        b.slopes(potential=np.tri(nh3.mol.nao))


def test_nonsymmetric_ties_and_bad_pencils(nh3):
    r = deg.kernel(nh3, [1, 2], 'EA', frozen=1, backend='cpu')
    for bad, message in (([[0., 1.], [0., 0.]], 'defective'),
                         ([[0., 1.], [-1., 0.]], 'non-real')):
        test = replace(r, dipole_matrix=-np.array(bad)[:, :, None]*FIELD)
        with pytest.raises(ValueError, match=message):
            test.slopes(field=FIELD)
    s = bench.mix(3)
    a = np.linalg.inv(s) @ np.diag([.2, .7, .7]) @ s
    projectors = deg._projectors(a, 1.e-9)
    assert [k for _, k, _ in projectors] == [1, 2]
    for w, k, p in projectors:
        assert_allclose(a @ p, w*p, atol=1.e-12)
        assert_allclose(np.trace(p), k, atol=1.e-12)
        assert_allclose(p @ p, p, atol=1.e-12)


def test_complete_degeneracy(nh3):
    mf = scf.RHF(geometry('ch4')).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    with pytest.raises(ValueError, match='complete'):
        deg.kernel(mf, [0, 1], 'IP', backend='cpu', frozen=1)
    with pytest.raises(ValueError, match='complete'):
        deg.kernel(nh3, [0, 1], 'EE', backend='cpu', frozen=1)
    with pytest.raises(ValueError, match='singular'):
        deg.kernel(nh3, [1, 2], 'EE', basis=np.ones((2, 2)))
    with pytest.raises(ValueError, match='consecutive'):
        deg.kernel(nh3, [1, 3], 'EE')
    # The centroid can also cover a near-degenerate cluster. A splitting
    # matrix requires a common eigenvalue to much higher accuracy.
    mol = nh3.mol
    d = 5.e-7*orca.directions('nh3')[1]
    moved = mol.set_geom_(mol.atom_coords()+d, unit='Bohr', inplace=False)
    mf = scf.RHF(moved).run(conv_tol=1.e-12, conv_tol_grad=1.e-11)
    near = scalar.kernel(mf, 'IP', 1, frozen=1, backend='cpu', group_degenerate=True)
    assert near.indices == (1, 2)
    with pytest.raises(ValueError, match='root spread'):
        deg.kernel(mf, [1, 2], 'IP', frozen=1, backend='cpu')
    p = scalar._prepare(nh3, 'IP', 1, 1, False, None, 'cpu', True,
                        (0., 0., 0.), True, 1.e-7, 1.e-10, 150)
    with pytest.raises(ValueError, match='unresolved'):
        deg._matrices(replace(p, gap=1.e-7, right_residual=9.e-9), None)


@pytest.mark.parametrize('name,fit', [('nh3', False), ('ch4', True)])
def test_displaced_matrices(name, fit):
    bench.check(name, fit, kinds=('coordinate', 'field'))


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_methane_one_bond_preserves_a_pair(sector):
    """Three T_d roots split into a single root and a C_3v pair."""
    mol = geometry('ch4')
    opts = dict(frozen=1, backend='cpu', z_tol=1.e-10)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    r = deg.kernel(mf, [0, 1, 2], sector, basis=bench.mix(3), **opts)
    d = np.zeros((5, 3))
    d[1] = 1/np.sqrt(3)
    with pytest.raises(ValueError, match='split all'):
        r.branches(d)
    simple, pair = r.branches(d, group_degenerate=True)
    assert (simple.multiplicity, pair.multiplicity) == (1, 2)
    assert_allclose(r.slopes(d), [simple.slope, pair.slope, pair.slope], atol=1.e-10)
    assert_allclose(simple.projector+pair.projector, np.eye(3), atol=1.e-10)
    # Recompute the isolated branch and the remaining centroid on both
    # sides. The pair is below the simple branch for a contracted bond.
    samples = []
    for k in (2, 1, -1, -2):
        m = mol.set_geom_(mol.atom_coords()+k*.000125*d, unit='Bohr', inplace=False)
        mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=1.e-11, max_cycle=150)
        a = scalar.kernel(mf, sector, 0 if k > 0 else 2, **opts)
        b = scalar.kernel(mf, sector, 1, group_degenerate=True, **opts)
        assert b.indices == ((1, 2) if k > 0 else (0, 1))
        samples.append((a, b))
    for branch, group in zip((simple, pair), zip(*samples)):
        for field in ('dm1', 'gradient', 'dipole'):
            a, b, c, e = (getattr(x, field) for x in group)
            limiting = (4*(b+c)-(a+e))/6
            assert_allclose(getattr(branch, field), limiting, atol=2.e-8, rtol=0.)


def test_orca_archive():
    rows = json.loads(orca.DATA.read_text())
    assert len(rows) == 24
    for key, row in rows.items():
        sector, k, root = key.split('_')
        assert int(k) in orca.SHIFTS
        assert row['nroots'] == len(row['rhs']) == {'EE': 6, 'IP': 4, 'EA': 3}[sector]
        assert abs(row['energy']-row['reference']-row['rhs'][int(root)-1]) < 5.01e-7
    orca.compare(rows, 'cpu')
