"""Checks for isolated CAS-srDFT state derivatives after weighted optimization."""
import numpy as np
import pytest
from pyscf import fci

from benchmarks import cas_srdft_roots_orca as orca
from benchmarks.cas_srdft_grad import solve as solve_one
from benchmarks.cas_srdft_roots import CASES, SYSTEMS, check, curvature, solve
from electrolites._srdft_kernel import semilocal
from electrolites.cas_srdft import ShortRangeXC
from electrolites.cas_srdft_response import gradient, response


@pytest.mark.parametrize('method,correlation,d', [
    ('srLDA', 'VWN5', 1), ('srLDA', 'PW92', 1), ('srPBE', 'PW92', 4), ('srPBE0', 'PW92', 4)])
def test_local_charge_spin_kernel(method, correlation, d):
    func = ShortRangeXC(method, .4, correlation)
    rng = np.random.default_rng(324)
    x = rng.normal(scale=.03, size=(2, d, 12))
    x[0, 0] += .4
    x[1, 0] += .15
    y = rng.normal(scale=.1, size=x.shape)
    _, v, k = semilocal(func, x, second=True)
    h = 1.e-5
    (ep, vp), (em, vm) = [semilocal(func, x+t*y, second=False) for t in [h, -h]]
    np.testing.assert_allclose((ep-em)/2/h, (v*y).sum(axis=(0, 1)), atol=5.e-10)
    np.testing.assert_allclose((vp-vm)/2/h, np.einsum('atbup,bup->atp', k, y), atol=1.e-9)


@pytest.mark.parametrize('case', ['lih', 'ion', 'full'])
def test_reoptimized_energies_and_fields(case):
    states, sums, geo, field, minimum = check(CASES[case])
    assert minimum > .999
    assert abs(geo[:, -1]).max() < 2.e-7
    assert abs(field[-1]).max() < 2.e-6
    assert abs(geo[:, -1]).max() < .1*abs(geo[:, 0]).max()
    assert abs(sums[1]).max() < 1.e-8
    assert abs(sums[0]).max() > 1.e-4
    for k, mode in enumerate(states):
        for r in mode:
            d = r.diagnostics
            assert d['response_residual'] < 1.e-10
            assert d['rotation_residual'] < 1.e-7
            assert d['energy_error'] < 1.e-8
            assert d['potential_error'] < 1.e-8
            if k:
                assert d['target_ci_norm'] == 0.
            if case == 'full':
                assert d['orbital_variables'] == d['ci_variables'] == 0
            else:
                assert d['orbital_z_norm'] > 1.e-4 and d['ci_z_norm'] > 1.e-4
            assert abs(r.gradient().sum(axis=0)).max() < 1.e-9
            origin = np.array([.21, -.2, .1])
            np.testing.assert_allclose(r.dipole(origin)-r.dipole(),
                                       -r.mol.charge*origin, atol=2.e-12)
    if case != 'full':
        assert min(r.diagnostics['target_ci_norm'] for r in states[0]) > 1.e-4


@pytest.mark.parametrize('case', ['lih', 'lih0', 'ion', 'free', 'vwn', 'water'])
def test_rotation_curvature_includes_short_range_kernel(case):
    bare, interaction, errors = curvature(solve(**CASES[case]))
    assert abs(bare) > 1.e-4 and abs(interaction) > 1.e-4
    assert abs(errors[-1]) < 2.e-7


def test_state_order_phase_and_active_orbital_rotations():
    sr = solve(**CASES['free'])
    kinds = ['linearized', 'ss']
    target = [response(sr, 0, kind=k) for k in kinds]
    density = .5*(target[0].make_rdm1(True)+response(sr, 1, kind='linearized').make_rdm1(True))
    np.testing.assert_allclose(density, sr.dm, atol=1.e-8, rtol=0.)
    rotation, _ = np.linalg.qr(np.random.default_rng(34).normal(size=(3, 3)))
    mo = sr.mo_coeff.copy()
    mo[:, 1:4] = mo[:, 1:4] @ rotation
    sr.mo_coeff = mo
    sr.ci = [fci.addons.transform_ci_for_orbital_rotation(ci, 3, sr.mc.nelecas, rotation)
             for ci in [sr.ci[1], -sr.ci[0]]]
    sr.e_states = sr.e_states[::-1]
    sr.e_states_ss = sr.e_states_ss[::-1]
    for kind, ref in zip(kinds, target):
        r = response(sr, 1, kind=kind, block_size=589)
        assert r.diagnostics['root'] == 0
        assert abs(r.e_tot-ref.e_tot) < 1.e-11
        np.testing.assert_allclose(r.make_rdm1(True), ref.make_rdm1(True), atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(r.gradient([2, 1]), ref.gradient()[[2, 1]], atol=1.e-10, rtol=0.)


def test_single_state_and_zero_weight():
    sr = solve_one('h2')
    ref = sr.nuc_grad_method().kernel()
    for k in ('ss', 'linearized'):
        np.testing.assert_allclose(gradient(sr, 0, kind=k, atmlst=[1]), ref[[1]], atol=5.e-7)
    sr = solve(**dict(CASES['lih'], weights=(1., 0.)))
    first, second = [response(sr, i, kind='ss') for i in (0, 1)]
    np.testing.assert_allclose(first.gradient(), sr.nuc_grad_method().kernel(), atol=1.e-8)
    assert first.diagnostics['target_ci_norm'] < 1.e-8
    assert second.diagnostics['target_ci_norm'] > 1.e-3


def test_nonisolated_atomic_triplet(monkeypatch):
    monkeypatch.setitem(SYSTEMS, 'oxygen', ('O 0 0 0', 2, 3, 4))
    sr = solve('oxygen', 'srLDA', (1/3,)*3, basis='sto-3g')
    assert np.ptp(sr.e_states) < 1.e-8
    for k in ('ss', 'linearized'):
        with pytest.raises(ValueError, match='non-isolated target'):
            response(sr, 1, kind=k)


def test_safeguards():
    sr = solve(**CASES['lih'])
    for state in (-1, True, 2):
        with pytest.raises(ValueError, match='state must index'):
            response(sr, state, kind='ss')
    for opts, message in [({'kind': 'ci'}, 'kind'), ({'gap_tol': 1.}, 'non-isolated'),
                          ({'max_det': 3}, 'max_det'), ({'curvature_tol': 4.}, 'singular'),
                          ({'stationarity_tol': np.inf}, 'stationarity')]:
        with pytest.raises(ValueError, match=message):
            response(sr, 0, **dict({'kind': 'ss'}, **opts))
    sr.e_states_ss[1] += .01
    with pytest.raises(ValueError, match='target energy'):
        response(sr, 1, kind='ss')
    sr.ci[1] *= 1.1
    with pytest.raises(ValueError, match='orthonormal CI'):
        response(sr, 1, kind='linearized')
    sr.converged = False
    with pytest.raises(ValueError, match='converge'):
        response(sr, 0, kind='linearized')


def test_changed_state_average():
    sr = solve(**CASES['lih0'])
    sr.weights = np.array([.6, .4])
    with pytest.raises(ValueError, match='weights'):
        response(sr, 1, kind='ss')


@pytest.mark.parametrize('xc', orca.METHODS[:3])
def test_orca7_two_root_five_point_controls(xc):
    gradients = []
    for name, avg, roots, g, errors in orca.compare(xc):
        assert abs(avg) < 3.5e-6 and abs(roots).max() < 3.5e-6
        assert abs(errors[-1]).max() < 3.e-7
        assert abs(errors[-1]).max() < .12*abs(errors[1]).max()
        assert name in (xc, 'CI-'+xc)
        gradients.append(g)
    assert np.min(abs(gradients[0]-gradients[1])) > 2.e-3
