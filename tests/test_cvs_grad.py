"""Analytic CVS response, projected metrics, and state-following tests."""

from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, gto, scf

from benchmarks import cvs_grad as dense
from benchmarks import cvs_grad_orca as orca
from electrolites import _charged_host as host
from electrolites import _cvs_orbitals, _cvs_roots as roots, cvs, cvs_grad, eom_charged_grad


@pytest.mark.parametrize('name', [k for k, (m, *_) in dense.CASES.items() if m != 'ROHF'])
def test_independent_derivatives(name):
    """All nuclei and all components of an electronic one-body perturbation."""
    dense.check(name)


def test_singlet_dual_inverse():
    rng = np.random.default_rng(219)
    no, nv = 3, 4
    n = no * nv
    r = rng.normal(size=(4, n + n*(n+1)//2))
    dual = cvs._singlet_dual(r, no, nv)
    assert_allclose(roots._inverse_metric(dual, no, nv), r, atol=1e-14, rtol=0)


def test_degenerate_guard_is_complete():
    """A distant pi doublet with roundoff-sized splitting must not spoil root zero."""
    matrix = np.diag([1., 2., 3., 3.])
    matrix[2, 3], matrix[3, 2] = 1e-14, -1e-14
    w, r, left = roots.charged._dense(lambda x, _: x @ matrix.T, 4, np, 3,
                                      complete_ties=True)
    assert_allclose(w, [1., 2., 3., 3.])
    left = roots._pair(w, r, w, left)
    assert_allclose(left @ r.T, np.eye(4), atol=1e-13)
    assert_allclose(matrix @ r.T, r.T * w, atol=1e-13)


def test_cvs_source_and_core_response():
    """Deleting either CVS term breaks an independently differentiated EE energy."""
    mc, eris = dense.reference('water')
    p = cvs.space(mc, 0, 'EE')
    pairs = roots.solve(mc, False, False, 0, p, 1, 1e-12, eris)
    assert pairs.outside[0] > .01 and pairs.right_residual[0] < 1e-9
    r, left = (roots.unpack(mc, False, 'EE', a[0]) for a in (pairs.right, pairs.left))
    assert np.linalg.norm(pairs.jr1[0][0][1:]) > 1e-3
    assert_allclose(r[0][1:], 0., atol=0)
    active = np.array([0]), np.arange(1, mc.nocc)

    def value(jr1=pairs.jr1[0], core=(active,)):
        de, _, _ = host.response(mc, eris, False, 'EE', r, left, pairs.energy[0],
                                 1e-10, jr1=jr1, core=core)
        return de[1, 1]

    with np.load(dense.DATA / 'water.npz') as data:
        expected = data['points'][4, :, 0, 0] @ [1., -8., 8., -1.] / (12*data['steps'][4])
    assert abs(value() - expected) < 2e-8
    assert abs(value(jr1=None) - expected) > 2e-7
    assert abs(value(core=None) - expected) > 1e-4


def test_ip_without_a_single_hole_configuration():
    """A beta core with net alpha loss has zero projected 1h amplitude."""
    core = {'beta': 0}
    mc, eris = dense.reference('nh2')
    p = cvs.space(mc, core, 'IP', spin='alpha')
    assert not len(p.singles)
    pairs = roots.solve(mc, True, False, core, p, 1, 1e-12, eris)
    assert np.linalg.norm(pairs.jr1[0][0]) > .01
    r = cvs_grad.kernel(mc, core, 'IP', spin='alpha', tracker=cvs_grad.Tracker(), nroots=2)
    assert r.selection.accepted and r.excitation is None

    def energy(h):
        m, e = dense.reference('nh2', 4, h)
        ip = m.EOMIP()
        imds = ip.make_imds(e)
        k = dense._indices(ip, 'IP', core, 'alpha', 0)
        block = np.column_stack([ip.matvec(v, imds=imds)[k] for v in np.eye(ip.vector_size())[k]])
        return m.e_tot + np.linalg.eigvals(block).real.min()

    samples = np.asarray([energy(.001*k) for k in dense.SHIFTS])
    expected = samples @ [1., -8., 8., -1.] / .012
    assert abs(r.gradient[1, 1] - expected) < 1e-8


@pytest.mark.parametrize('u', [False, True])
def test_all_holes_ip_reduces_to_unprojected(u):
    mc, _ = dense.reference('nh2' if u else 'water')
    spin = 'alpha' if u else None
    core = ({s: range(n) for s, n in zip(('alpha', 'beta'), mc.nocc)} if u else range(mc.nocc))
    r = cvs_grad.kernel(mc, core, 'IP', spin=spin, relative=False)
    full = eom_charged_grad.kernel(mc, 'IP', spin=spin, relative=False)
    assert r.outside_norm < 1e-12
    assert r.relative_gradient is r.difference_dm1 is None
    assert_allclose(r.omega, full.omega, atol=2e-10, rtol=0)
    assert_allclose(r.gradient, full.gradient, atol=2e-9, rtol=0)
    assert_allclose(r.dm1, full.dm1, atol=2e-9, rtol=0)


@pytest.mark.parametrize('sector', ['EE', 'IP'])
@pytest.mark.parametrize('one', [False, True])
def test_core_and_state_switch(sector, one):
    """Two distant LiH molecules exchange the order of their core orbitals."""
    def mol(z):
        return gto.M(atom=f'Li 0 0 0; H 0 0 {z}; Li 15 0 0; H 15 0 1.55',
                     basis='sto-3g', verbose=0)

    mf = scf.RHF(mol(1.50)).set(conv_tol=1e-12)
    scan = cvs_grad.Scanner(mf, 0 if one else [0, 1], sector, nroots=2, relative=False)
    e, g = scan(mol(1.50))
    assert scan.converged and scan.result.index == 0 and g.shape == (4, 3)
    assert scan.result.selection.scores is None and scan.result.core_overlap is None
    scan.atmlst = [0, 2]
    e, g = scan(mol(1.60))
    end = scan.result
    assert scan.e_tot == e and g.shape == (2, 3)
    assert end.core_overlap > .999 and end.selection.scores[end.index] > .999
    assert end.index == (0 if one else 1)
    assert end.core_columns == (((1,),) if one else ((0, 1),))
    with pytest.raises(ValueError, match='keep atoms'):
        scan(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0))
    assert not scan.converged and scan.result is end


def test_tracker_rollback(monkeypatch):
    mc, _ = dense.reference('water')
    tracker = cvs_grad.Tracker()
    r = cvs_grad.kernel(mc, iter([0]), tracker=tracker, nroots=2)
    assert tracker.index == r.index and r.selection.accepted
    assert r.excitation == r.omega
    assert mc.l1 is None and mc.l2 is None
    old = tracker._core_reference, tracker._reference
    with pytest.raises(ValueError, match='ChargedTracker'):
        eom_charged_grad.kernel(mc, 'IP', tracker=tracker, nroots=2)
    with pytest.raises(ValueError, match='initial core'):
        cvs_grad.kernel(mc, 1, tracker=tracker, nroots=2)

    def fail(*args, **kwargs):
        raise RuntimeError('response failed')

    with monkeypatch.context() as patch:
        patch.setattr(host, 'response', fail)
        with pytest.raises(RuntimeError, match='response failed'):
            cvs_grad.kernel(mc, 0, tracker=tracker, nroots=2)
    assert tracker._core_reference is old[0] and tracker._reference is old[1]
    solve = roots.solve

    def ambiguous(*args):
        pairs = solve(*args)
        dup = [0, 0, 2]
        return replace(pairs, right=pairs.right[dup], left=pairs.left[dup])

    with monkeypatch.context() as patch:
        patch.setattr(roots, 'solve', ambiguous)
        with pytest.raises(RuntimeError, match='state tracking rejected'):
            cvs_grad.kernel(mc, 0, tracker=tracker, nroots=2)
    assert tracker._core_reference is old[0] and tracker._reference is old[1]
    after = cvs_grad.kernel(mc, 0, tracker=tracker, nroots=2)
    assert after.selection.scores[0] > .9999999
    assert_allclose(after.gradient, r.gradient, atol=1e-11, rtol=0)


@pytest.mark.parametrize('sector,spin', [('EE', None), ('IP', 'alpha')])
def test_unrestricted_tracking(sector, spin):
    tracker = cvs_grad.Tracker()
    for h in (0., .001):
        mc, _ = dense.reference('nh2', 4, h)
        r = cvs_grad.kernel(mc, {'alpha': 0}, sector, spin=spin,
                            tracker=tracker, nroots=2, relative=False)
        assert r.core_columns == ((0,), ()) and r.index == 0
    assert r.core_overlap > .999 and r.selection.scores[0] > .999


def test_isolation_and_validation():
    mc, _ = dense.reference('water')
    for kw in ({'spin': 'alpha'}, {'sector': 'EA'}, {'index': True}, {'nroots': 0},
               {'nroots': 999}, {'tracker': cvs_grad.Tracker()}, {'relative': 1},
               {'tracker': eom_charged_grad.ChargedTracker(), 'nroots': 2},
               {'conv_tol': 0}, {'z_tol': np.nan}):
        with pytest.raises(ValueError):
            cvs_grad.kernel(mc, 0, **kw)
    with pytest.raises(ValueError, match='unfrozen'):
        cvs_grad.kernel(mc, mc.nocc)
    with pytest.raises(ValueError, match='core_threshold'):
        cvs_grad.Tracker(core_threshold=0.)
    with pytest.raises(ValueError, match='nearly degenerate'):
        _cvs_orbitals.relax(np.eye(2), np.eye(2), np.ones(2), (np.array([0]), np.array([1])))
    with pytest.raises(RuntimeError, match='ambiguous'):
        cvs_grad._match(np.eye(2), np.ones((2, 1))/np.sqrt(2), np.eye(2), .5)
    with pytest.raises(RuntimeError, match='rejected'):
        cvs_grad._match(np.eye(2)[:, :1], np.eye(2)[:, 1:], np.eye(2), .5)
    # In a closed-shell unrestricted reference the two IP spin labels are tied.
    u = cc.UCCSD(mc._scf.to_uhf()).run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=180)
    with pytest.raises(ValueError, match='isolated'):
        cvs_grad.kernel(u, 0, 'IP')
    a = cvs_grad.kernel(u, 0, 'IP', spin='alpha')
    b = cvs_grad.kernel(mc, 0, 'IP')
    assert_allclose(a.gradient, b.gradient, atol=2e-8, rtol=0)
    assert_allclose(a.omega, b.omega, atol=2e-9, rtol=0)


def test_orca_archive():
    data = json.loads(orca.DATA.read_text())
    assert set(data['cases']) == set(orca.SYSTEMS)
    assert set(data['sensitivity']) == set(orca._sensitivity())
    assert data['probes']['ee']['nonfinite'] > 0
    assert data['probes']['ip_engrad']['normal'] is False
    failed = data['probes']['ip_uhf_tight']
    assert failed['exit_code'] == 0 and not failed['normal']
    assert 'UHF_Solve' in failed['diagnostic']
    assert 'DoCVS false' in orca._input('water_full')
    for option, pair in data['sensitivity'].items():
        name = 'water_full' if option == 'full_tight' else 'water'
        assert_allclose(pair, data['cases'][name]['center'], atol=2e-11, rtol=0)
    for name in orca.ref.SYSTEMS:
        g, rel = orca.ref.gradients(data, name)
        assert np.isfinite(g).all() and np.isfinite(rel).all()
        assert 'DoCVS true' in orca._input(name)
        assert 'NoFrozenCore' in orca._input(name)
    # The RHF residual against ORCA is reproducible. An independent
    # right-only matrix resolves a much tighter derivative tolerance.
    mc = orca.ref._reference('water', False, None, frozen=0)
    r = cvs_grad.kernel(mc, 0, 'IP', z_tol=1e-10)
    orca.water_diagnostic(orca.WATER, data, r)
    g, _ = orca.ref.gradients(data, 'water')
    assert 3e-6 < np.max(abs(g - r.gradient)) < 4e-6
    mc = orca.ref._reference('nh2_alpha', False, None, frozen=0)
    a = cvs_grad.kernel(mc, {'alpha': 0}, 'IP', spin='alpha', z_tol=1e-10)
    g, dg = orca.ref.gradients(data, 'nh2_alpha')
    assert_allclose(a.gradient, g, atol=1e-7, rtol=0)
    assert_allclose(a.relative_gradient, dg, atol=2e-7, rtol=0)


@pytest.mark.parametrize('sector,atom,bond', [('IP', 'F', .98), ('EE', 'Li', 1.60)])
def test_optimizer(sector, atom, bond, tmp_path, monkeypatch):
    pytest.importorskip('geometric')
    from pyscf.geomopt import geometric_solver

    monkeypatch.chdir(tmp_path)
    mol = gto.M(atom=f'{atom} 0 0 0; H 0 0 {bond}', basis='sto-3g', verbose=0)
    scan = cvs_grad.Scanner(scf.RHF(mol).set(conv_tol=1e-13), 0, sector,
                            nroots=2, relative=False)
    initial, _ = scan(mol)
    ok, end = geometric_solver.kernel(scan, maxsteps=25,
                                      convergence_gmax=1e-6, convergence_grms=1e-6)
    energy, de = scan(end)
    print(sector, 'bond', np.linalg.norm(np.diff(end.atom_coords(unit='Angstrom'), axis=0)),
          'max gradient', abs(de).max())
    assert ok and energy < initial - 1e-4 and abs(de).max() < 1e-6
    assert scan.result.index == 0 and scan.result.selection.accepted
