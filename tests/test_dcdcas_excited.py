"""Selected-root DCD-CAS(2) responses against independent external controls."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, mcscf
from scipy.linalg import block_diag

from benchmarks import dcdcas_gradient as bench
from benchmarks import dcdcas_gradient_orca as orca
from electrolites.dcdcas import dcdcas2
from electrolites.dcdcas_grad import gradient, response


@pytest.mark.parametrize('root,dedicated', [(1, True), (2, False)])
def test_explicit_h4_perturbations(root, dedicated):
    de, analytic, errors = bench.integral_check(root=root, dedicated=dedicated,
                                                refine=True, step=1.e-4)
    assert abs(de) < 1.e-11
    assert abs(analytic).min() > .1
    assert abs(errors[:, -1]).max() < 8.e-8


@pytest.mark.parametrize('name,root,order,dedicated,nfrozen', [
    ('sa', 1, 3, False, 0),
    ('beh', 2, 2, False, 0),
    ('ch2', 1, 2, True, 1),
    ('ch2', 2, 2, True, 1),
    ('water', 1, 2, True, 1),
])
def test_reoptimized_derivatives(name, root, order, dedicated, nfrozen):
    case = dict(bench.CASES[name], refine=True)
    if name == 'sa':
        case.update(weights=[.7, .3])
    options = dict(order=order, difference_dedicated=dedicated, nfrozen=nfrozen)
    r, g, err = bench.geometry(case, options, root=root, components=[(1, 2)], step=.004)
    assert abs(err[0, -1]) < 1.e-7
    assert_allclose(g.sum(axis=0), 0., atol=1.e-10)
    assert_allclose(np.cross(r.mol.atom_coords(), g).sum(axis=0), 0., atol=2.e-10)
    assert_allclose(r.gradient([1, 0]), g[[1, 0]], atol=2.e-12, rtol=0)
    assert r.diagnostics['root'] == root
    assert r.diagnostics['dressing_residual'] < 1.e-11
    assert r.diagnostics['response_residual'] < 1.e-10
    if name == 'ch2' and root == 1:
        # One odd and two even singlets under reflection in the molecular
        # plane. The odd root has no same-symmetry mixing in CAS(2,2).
        assert r.diagnostics['dressed_z_norm'] < 1.e-11
        assert abs(r.diagnostics['bias']) > .001
    else:
        assert r.diagnostics['dressed_z_norm'] > 1.e-6
    assert 0. < r.diagnostics['bias_ratio_bound'] < 1.
    if name in ('ch2', 'beh'):
        _, mu_err = bench.dipole(case, options, root=root)
        assert abs(mu_err[-1]) < 3.e-7
        shift = np.array([.2, -1., .5])
        assert_allclose(r.dipole(shift)-r.dipole(), -r.mol.charge*shift, atol=2.e-11, rtol=0)


def test_orca_excited_state_tables():
    rows = [row for k, three in ((1, False), (1, True), (2, True))
            for row in orca.compare(root=k, three=three)]
    assert len(rows) == 18
    assert max(abs(row[2]) for row in rows) < 1.e-8
    assert max(abs(row[-1]) for row in rows) < 8.e-8
    assert abs(rows[6][3]-rows[8][3]) > 1.e-3
    assert abs(rows[-1][3]-rows[-2][3]) > 1.e-4


def test_lif_mixed_state():
    weight, g, err = bench.avoided_crossing(7., root=1)
    assert .82 < weight < .83
    assert abs(g[1]-g[0]) > 4.e-4 and abs(g[2]-g[1]) > 3.e-5
    assert abs(err[-1]).max() < 4.e-8


def test_full_space_excited_fci_gradient():
    mc = bench.reference(**bench.CASES['h4'])
    exact = mcscf.CASCI(mc._scf, 4, 4)
    exact.fcisolver = fci.direct_spin0.FCISolver(mc.mol)
    exact.fcisolver.nroots = 3
    exact.fcisolver.conv_tol = 1.e-14
    exact.kernel()
    assert exact.converged
    r = response(mc, root=1, order=2)
    assert_allclose(r.e_tot, exact.e_tot[1], atol=1.e-11, rtol=0)
    assert_allclose(r.gradient(), exact.nuc_grad_method().kernel(state=1), atol=1.e-10, rtol=0)
    assert r.diagnostics['bias'] == r.diagnostics['dressed_z_norm'] == 0.


def test_spectator_degeneracy_and_both_sides_of_a_multiplet():
    mc = bench.reference('Be 0 0 0', 'sto-3g', 4, 2)
    e = dcdcas2(mc).blocks[0.].e_dressed
    assert e[1] - e[0] > .1 and np.ptp(e[1:4]) < 1.e-10
    for root in (1, 3):
        with pytest.raises(ValueError, match='non-isolated'):
            response(mc, root=root)
    for root in (0, 9):
        assert_allclose(gradient(mc, root=root), 0., atol=1.e-10)


def test_anchor_rotations_wrong_root_and_mixing():
    mc = bench.reference(**bench.CASES['sa'])
    r = response(mc, root=1, order=2)
    rng = np.random.default_rng(62)
    u = [np.linalg.qr(rng.normal(size=(n, n)))[0] for n in (1, 2, mc.mol.nao-3)]
    mc.mo_coeff = mc.mo_coeff @ block_diag(*u)
    mc.ci = [-fci.addons.transform_ci_for_orbital_rotation(ci, 2, mc.nelecas, u[1])
             for ci in mc.ci]
    rotated = response(mc, root=1, order=2, anchor=r.anchor)
    assert rotated.diagnostics['anchor_overlap'] > 1.-1.e-10
    assert rotated.diagnostics['anchor_competitor'] < 1.e-10
    assert_allclose(r.gradient(), rotated.gradient(), atol=1.e-10, rtol=0)
    assert_allclose(r.make_rdm1(True), rotated.make_rdm1(True), atol=1.e-10, rtol=0)
    with pytest.raises(ValueError, match='ambiguous'):
        response(mc, root=0, anchor=r.anchor)
    base = response(mc, root=0)
    mixed = replace(base.anchor, ci=(base.anchor.ci + rotated.anchor.ci)/np.sqrt(2))
    with pytest.raises(ValueError, match='ambiguous'):
        response(mc, root=1, anchor=mixed)
    with pytest.raises(ValueError, match='incompatible'):
        response(bench.reference(**bench.CASES['beh']), root=1, anchor=r.anchor)


def test_dressed_order_and_bias_guard():
    mc = bench.reference(**bench.CASES['sa'])
    for bad in [-1, 3, True, 1.]:
        with pytest.raises(ValueError, match='root'):
            response(mc, root=bad)
    b = dcdcas2(mc, order=2).blocks[0.]
    high = response(mc, root=2, order=2)
    assert high.diagnostics['bias_ratio_bound'] > 1.
    assert high.e_tot == pytest.approx(b.e_tot[2], abs=1.e-11, rel=0.)
    assert high.diagnostics['dressed_gap'] == pytest.approx(b.e_dressed[2]-b.e_dressed[1])
    with pytest.raises(ValueError, match='bias series'):
        response(mc, root=2, order=2, require_bias_bound=True)
    plain = response(mc, root=np.int64(2), order=0, require_bias_bound=True)
    assert_allclose(plain.e_tot, b.e_dressed[2], atol=1.e-11, rtol=0)
    assert plain.diagnostics['dressed_z_norm'] == 0.
    assert np.linalg.norm(plain.gradient() - high.gradient()) > 1.e-3
