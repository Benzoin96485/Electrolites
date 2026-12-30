"""Fixed canonical windows, masked states and the missing orbital rotations."""
from copy import copy
import json

import numpy as np
import pytest
from pyscf import gto, scf
from scipy.linalg import eigh

from benchmarks.td_window_grad import ATOMS, CASES, check, selection, solve
from benchmarks.td_window_grad_density import audit
from benchmarks.td_window_grad_orca import ARCHIVE, VECTORS, inputs, replay
from benchmarks.triplet_grad import _polish
from electrolites import cis_d, dh_td, td_window_grad as grad, triplet_grad, xas


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    _polish(mf)
    return mf


@pytest.mark.parametrize('case', CASES)
def test_geometry_and_field(case):
    result = check(case, level=0, step=.00025)
    assert result['backend'] == 'cpu'
    assert result['pair_count'] > 0 and result['complement_residual'] > 1.e-5
    assert max(result['translation'], result['root_residual'], result['canonical_residual'],
               result['orbital_residual']) < 1.e-8
    assert result['tda'] == ('-tda-' in case)
    assert result['tda'] or result['y_norm'] > 1.e-5
    for row in result['checks']:
        assert row['min_overlap'] > .999
        assert abs(row['error']) < 2.e-8, row


@pytest.mark.parametrize('case', ['mask-hf-s1-td-opt', 'both-hf-t1-tda-eq'])
def test_point_potential(case):
    result = check(case, level=0, point=True)
    for row in result['checks']:
        assert abs(row['error']) < 2.e-8, row


@pytest.mark.parametrize('tda', [True, False])
@pytest.mark.parametrize('singlet', [True, False])
def test_full_limit_and_frozen_count(water, tda, singlet):
    td = (water.TDA() if tda else water.TDHF()).set(nstates=3, conv_tol=1.e-9, singlet=singlet)
    full = grad.solve_window(td)
    ref = triplet_grad._restricted_gradient(grad._lift(full, 1)[0], 1, True, 512, 1.e-10, 80, 1.e-6)
    got = grad.analyze(full)
    for k in ('density', 'difference', 'gradient'):
        np.testing.assert_allclose(got[k], ref[k], atol=1.e-11, rtol=0.)
    assert got['complement_residual'] == got['occupied_response_norm'] == 0.
    assert got['virtual_response_norm'] == 0. and got['virtual_min_gap'] is None
    native = cis_d.solve_frozen(td, 1, solver='dense')
    window = grad.solve_window(td, orbwin=(1, -1, -1, -1))
    a, b = grad.analyze(native), grad.analyze(window)
    for k in ('density', 'difference', 'gradient', 'excitation'):
        np.testing.assert_allclose(a[k], b[k], atol=1.e-10, rtol=0.)
    assert a['occupied_min_gap'] > 1. and a['virtual_min_gap'] is None
    assert native.frozen == 1 and td.xy is None


@pytest.mark.parametrize('tda', [True, False])
def test_core_spectrum_and_native_frozen_list(water, tda):
    td = (water.TDA() if tda else water.TDHF()).set(nstates=2, conv_tol=1.e-9)
    bounds = (0, 0, 5, 10)
    sticks = xas.analyze(td, bounds)
    roots = grad.solve_window(td, orbwin=bounds)
    np.testing.assert_allclose(roots.e, sticks['energy'], atol=1.e-10, rtol=0.)
    native = copy(td).set(frozen=[1, 2, 3, 4, 11, 12], lindep=1.e-14, max_cycle=100).run()
    np.testing.assert_allclose(grad.kernel(native, 2), grad.kernel(roots, 2), atol=1.e-8, rtol=0.)
    assert td.xy is None and td.frozen is None


def test_mask_permutation_phase_and_iterative(water):
    td = water.TDHF().set(nstates=3, singlet=False, conv_tol=1.e-10, lindep=1.e-18)
    opts = selection('mask')
    roots = dh_td.solve_window(td, **opts)
    other = grad.solve_window(td, occupied=opts['occupied'][::-1], virtual=opts['virtual'][::-1],
                              pair_mask=opts['pair_mask'][::-1, ::-1], solver='iterative')
    other.xy = [(-x, -y) for x, y in other.xy]
    a, b = grad.analyze(roots, 2), grad.analyze(other, 2)
    np.testing.assert_array_equal(a['pair_mask'], opts['pair_mask'])
    a['pair_mask'][:] = False
    np.testing.assert_array_equal(roots.pair_mask, opts['pair_mask'])
    assert a['pair_count'] == b['pair_count'] == 8
    for k in ('density', 'difference', 'gradient', 'energy'):
        np.testing.assert_allclose(a[k], b[k], atol=1.e-9, rtol=0.)
    assert abs((a['difference']*water.get_ovlp()).sum()) < 1.e-11
    assert min(a['occupied_response_norm'], a['virtual_response_norm']) > 1.e-5
    assert td.xy is None and td.frozen is None


def test_rotation_adjoint_with_moving_metric():
    """Compare two independent generalized eigenproblems with the OO/VV adjoints."""
    rng = np.random.default_rng(431)
    active = np.array([[1, 0, 1], [0, 0, 1], [1, 1, 0], [1, 0, 1]], dtype=bool)
    p, m = rng.normal(size=(2, *active.T.shape))*active.T
    rp, rm = rng.normal(size=(2, *active.T.shape))*(~active.T)
    eo, ev = np.array([-3., -2., -1.7, -1.]), np.array([.2, .6, .9])
    err, do, dv = grad._Rotations(active, 1.e-7).project(p, m, rp, rm, False, eo, ev)
    assert err == 0.
    assert do[0, 3] == do[3, 0] == 0.

    def perturb(e):
        x, y = rng.normal(size=(2, len(e), len(e)))
        return x+x.T, y+y.T

    fo, so = perturb(eo)
    fv, sv = perturb(ev)

    def transform(e, f, s, h):
        c = eigh(np.diag(e)+h*f, np.eye(len(e))+h*s)[1]
        # Remove the symmetric first-order change due to orthonormality.
        return c*np.sign(c.diagonal()) + .5*h*s

    def value(h):
        o, v = transform(eo, fo, so, h), transform(ev, fv, sv, h)
        return 2*np.sum((v @ p @ o.T)*rp + (v @ m @ o.T)*rm)

    h = 1.e-6
    expected = np.sum(do*(fo-.5*so*(eo[:, None]+eo))) + np.sum(dv*(fv-.5*sv*(ev[:, None]+ev)))
    assert (value(h)-value(-h))/(2*h) == pytest.approx(expected, rel=0., abs=5.e-8)


def test_degenerate_masks():
    mol = gto.M(atom='F 0 0 0; H 0 0 .95', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    _polish(mf)
    td = mf.TDA().set(nstates=1)
    i, a = np.flatnonzero(abs(np.diff(mf.mo_energy)) < 1.e-9)[:2]
    assert i < 4 and a >= 5
    # Inclusion of the complete degenerate virtual pair does not select an axis.
    grad.kernel(grad.solve_window(td, occupied=[0]))
    with pytest.raises(NotImplementedError, match='degenerate occupied'):
        grad.kernel(grad.solve_window(td, occupied=[i]))
    with pytest.raises(NotImplementedError, match='degenerate virtual'):
        grad.kernel(grad.solve_window(td, occupied=[0], virtual=[a]))
    with pytest.raises(NotImplementedError, match='degenerate occupied'):
        grad.kernel(grad.solve_window(td, occupied=[0, i, i+1], virtual=[5, a, a+1],
                                      pair_mask=np.array([[1, 1, 1], [1, 0, 0], [0, 1, 1]], bool)))


def test_reject_stale_roots_and_orbitals(water):
    mf = copy(water)
    td = mf.TDHF().set(nstates=2, conv_tol=1.e-9)
    roots = grad.solve_window(td, **selection('mask'))
    x, y = roots.xy[0]
    y[0, 1] = 1.e-14
    with pytest.raises(ValueError, match='outside pair_mask'):
        grad.analyze(roots)
    y[0, 1] = 0.
    roots.xy[0] = x, -y
    with pytest.raises(RuntimeError, match='eigenvector residual'):
        grad.analyze(roots)
    roots.xy[0] = x, y
    roots.converged[0] = False
    with pytest.raises(ValueError, match='did not converge'):
        grad.analyze(roots)
    roots.converged[0] = True
    mf.mo_coeff = water.mo_coeff.copy()
    # Interchange two unselected virtuals while retaining their original energies.
    # The projected response remains an eigenpair and the Fock check must fail.
    mf.mo_coeff[:, [11, 12]] = mf.mo_coeff[:, [12, 11]]
    with pytest.raises(ValueError, match='canonical Fock'):
        grad.analyze(roots)
    mf.mo_occ = water.mo_occ.copy()
    mf.mo_occ[[0, 12]] = mf.mo_occ[[12, 0]]
    with pytest.raises(ValueError, match='occupations changed'):
        grad.analyze(roots)


def test_driver_checks(water):
    td = water.TDA().set(nstates=2)
    with pytest.raises(ValueError, match='orbwin'):
        grad.solve_window(td, orbwin=(0, 0, -1, -1), virtual=[6])
    with pytest.raises(NotImplementedError, match='conventional'):
        grad.solve_window(water.density_fit().TDA())
    roots = grad.solve_window(td, **selection('mask'))
    for kwargs in ({'state': 0}, {'gap_tol': -1.e-8}, {'canonical_tol': np.nan},
                   {'grid_response': 1}, {'tol': True}, {'block_size': 0}):
        with pytest.raises(ValueError):
            grad.analyze(roots, **kwargs)
    with pytest.raises(MemoryError, match='workspace'):
        grad.analyze(roots, max_memory=1.e-9)
    with pytest.raises(NotImplementedError, match='degenerate'):
        grad.analyze(roots, gap_tol=10.)
    roots.e[1] = roots.e[0]
    with pytest.raises(NotImplementedError, match='degenerate TD'):
        grad.analyze(roots)


def test_stale_point_model():
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    roots = solve(mol, 'hf', True, False, regime='opt', point=True)
    roots._td.with_solvent.eps += .5
    roots._td.with_solvent.build()
    with pytest.raises(ValueError, match='recompute'):
        grad.analyze(roots)


def test_orca_controls():
    data = json.loads(ARCHIVE.read_text())
    assert len(data['cases']) == 44
    assert len(list(inputs())) == 5*(len(data['cases'])+len(data['rejected'])) + 44*len(VECTORS)
    assert all(r['max_residual'] <= 1.01e-10 for r in data['cases'].values())
    assert min(data['rejected']['core/hf-t1-vac']['residuals']) > 1.e-5
    rows = {row['name']: row for row in replay(data)}
    assert abs(rows['all/hf-s1-vac']['error']) < 1.e-7
    assert abs(rows['virtual/hf-s1-vac']['error']) > 5.e-4

    for window, state in VECTORS:
        name = window+'/'+state
        ref, fd = data['cases'][name], rows[name]
        assert np.max(np.abs(np.subtract(ref['gradient'], fd['fd_gradient']))) > .005
        assert np.max(np.abs(np.subtract(ref['dipole'], fd['fd_dipole']))) > .008


@pytest.mark.parametrize('name', ['both/hf-s1-vactda', 'vlow/hf-t1-vac', 'hcn10/hf-t1-vac'])
def test_orca_density_diagnostic(name):
    row, = audit([name])
    np.testing.assert_allclose(row['fit'], [3., -1.], atol=5.e-6, rtol=0.)
    for k in ('source_error', 'diagonal_error', 'predicted_density_error',
              'predicted_gradient_error', 'predicted_dipole_error'):
        assert row[k] < 5.e-7
    if 'gradient_fd_error' in row:
        assert max(row['gradient_fd_error'], row['dipole_fd_error']) < 2.e-7


def test_interleaved_orbitals(water):
    mf = copy(water)
    order = np.array([2, 12, 0, 10, 4, 5, 8, 3, 7, 1, 11, 6, 9])
    mf.mo_coeff = water.mo_coeff[:, order].copy()
    mf.mo_occ = water.mo_occ[order]
    mf.mo_energy = water.mo_energy[order]
    opts = selection('mask')
    ref = grad.analyze(grad.solve_window(water.TDHF(), **opts))
    for key in ('occupied', 'virtual'):
        opts[key] = np.argsort(order)[opts[key]]
    got = grad.analyze(grad.solve_window(mf.TDHF(), **opts))
    for key in ('energy', 'density', 'gradient'):
        np.testing.assert_allclose(got[key], ref[key], atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError, match='occupied orbitals first'):
        grad.solve_window(mf.TDA(), orbwin=(0, 0, -1, -1))


def test_reject_rotated_donor(water):
    from electrolites._frozen_td import _solve_active
    donor = np.zeros((5, 1))
    donor[:2, 0] = 1/np.sqrt(2.)
    roots = _solve_active(water.TDA().set(nstates=1), 5, 8, slice(0, 1), slice(0, 8),
                          [1, 2, 3, 4], 'dense', donors=donor)
    with pytest.raises(NotImplementedError, match='localized donors'):
        grad.kernel(roots)
