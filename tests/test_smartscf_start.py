"""AO residuals, full diagonalization, rollback and native UHF saddle checks."""
import json

import numpy as np
import pytest

from benchmarks import smartscf_start as control
from benchmarks.smartscf import small_reference as reference, tight
from electrolites import _smartscf_start as ao
from electrolites import smartscf, trah


@pytest.mark.parametrize('bound', [None, .1, .02])
@pytest.mark.parametrize('orthogonal', [True, False])
def test_physical_diagonalization_and_first_order_bound(bound, orthogonal):
    rng = np.random.default_rng(120)
    n, dim = 3, 8
    if orthogonal:
        f = np.diag(-np.arange(dim, dtype=float))
    else:
        x = rng.normal(size=(dim, dim))
        f = x+x.T
    block, shift, coefficient = ao._diagonalize(np, f, n, bound)
    k = np.zeros_like(f)
    k[n:, :n] = block
    k -= k.T.copy()
    eye = np.eye(dim)
    u = np.linalg.solve(eye-k/2, eye+k/2)
    if bound is not None:
        eo, o = np.linalg.eigh(f[:n, :n])
        ev, v = np.linalg.eigh(f[n:, n:])
        gap = ev[:, None]-eo+shift
        assert np.min(gap) >= 1.e-6-1.e-12
        ratios = abs(v.T @ f[n:, :n] @ o)/gap
        assert np.max(ratios) == pytest.approx(coefficient, abs=1.e-13)
        assert coefficient <= bound+1.e-13 and shift > 0.
    else:
        assert shift == 0.
    lowest = np.linalg.eigh(f+shift*eye[:, n:] @ eye[n:, :])[1][:, :n]
    np.testing.assert_allclose(u[:, :n] @ u[:, :n].T, lowest @ lowest.T, atol=2.e-13, rtol=0.)


@pytest.mark.parametrize('kind', ['RHF', 'UHF'])
def test_ao_error_from_physical_fock(kind):
    mf = reference(kind)
    c, occ = trah._guess(mf, None)
    model = trah._Model(mf, c, occ)
    point = trah._Point(model, model.start)
    point.canonical()
    f, err = ao._commutator(point)
    d = np.asarray(mf.make_rdm1(c, occ)).reshape(f.shape)
    s = mf.get_ovlp()
    original = np.asarray(mf.get_fock(dm=mf.make_rdm1(c, occ))).reshape(f.shape)
    np.testing.assert_allclose(f, original, rtol=0., atol=5.e-12)
    np.testing.assert_allclose(err, original @ d @ s - s @ d @ original, atol=5.e-12, rtol=0.)
    assert np.max(abs(err)) > 1.e-3


def test_biased_constrained_coefficients():
    r = np.random.default_rng(20).normal(size=(5, 8))
    gram = r @ r.T
    c = ao._coefficients(gram, 3)
    gram[np.diag_indices(5)] *= [1.05, 1.05, 1.05, 1., 1.05]
    exact = np.linalg.solve(gram, np.ones(5))
    np.testing.assert_allclose(c, exact/exact.sum(), atol=1.e-11, rtol=0.)
    assert ao._coefficients(np.zeros((2, 2)), 0) is None


@pytest.mark.parametrize('kind,method', [('RHF', 'diis'), ('UHF', 'bfgs'), ('RKS', 'nr'),
                                         ('UKS', 'ah'), ('RHF', 'auto')])
def test_opening_and_switch(kind, method):
    mf = reference(kind)
    log = []
    result = smartscf.kernel(mf, method=method, start='ao', conv_tol_grad=1.e-8,
                             callback=log.append, max_first_order=.04)
    ref = tight(reference(kind))
    assert result['converged'] and result['stable'] and result['fallback'] is None
    assert result['start'] == 'ao' and result['history'] == log
    assert abs(mf.e_tot-ref.e_tot) < 2.e-9
    np.testing.assert_allclose(mf.make_rdm1(), ref.make_rdm1(), atol=1.e-6, rtol=0.)
    assert log[0]['kind'] == 'fdii' and log[0]['level_shift'] > 0.
    assert max(t.get('first_order', 0.) for t in log) <= .04+1.e-12
    kinds = {t['kind'] for t in log if t['accepted']}
    assert 'aodiis' in kinds
    if method == 'diis':
        assert kinds == {'fdii', 'aodiis'}
    else:
        assert ('bfgs' if method == 'auto' else method) in kinds


@pytest.mark.parametrize('start', ['ao', 'mixed', 'mo'])
def test_opening_preserves_frozen_and_permuted_orbitals(start):
    mf = reference('UHF', fit=True)
    c, occ = trah._guess(mf, None)
    order = np.random.default_rng(4).permutation(len(occ[0]))
    c, occ = c[:, :, order], occ[:, order]
    frozen = ([0, 1], [0, 4])
    r = smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, frozen=frozen, start=start,
                        method='ah', conv_tol_grad=1.e-8)
    assert r['converged'] and r['stable'] and r['constrained']
    np.testing.assert_array_equal(mf.mo_occ, occ)
    for s, idx in enumerate(frozen):
        np.testing.assert_allclose(mf.mo_coeff[s][:, idx], c[s][:, idx], atol=1.e-11, rtol=0.)


def test_failed_local_model_relaunches_diagonalization(monkeypatch):
    def unavailable(*args):
        return None, dict(reason='micro_limit', products=0, residual=.01)

    monkeypatch.setattr(smartscf, '_krylov', unavailable)
    result = smartscf.kernel(reference('RHF'), start='ao', method='ah',
                             so_start=.1, conv_tol_grad=1.e-8)
    assert result['converged'] and result['fallback'] is None
    launches = [t for t in result['events'] if t['reason'] == 'launch']
    assert [x['threshold'] for x in launches] == pytest.approx([.1, .01])
    for event in launches:
        trial = next(t for t in result['history'] if t['macro'] == event['macro'])
        assert trial['kind'] == 'fdii'


def test_failed_quasi_newton_reuses_ao_history(monkeypatch):
    monkeypatch.setattr(smartscf._Secants, 'apply', lambda self, g, inverse: -g)
    r = smartscf.kernel(reference('RHF'), start='ao', method='bfgs', conv_tol_grad=1.e-8)
    assert r['converged'] and not r['fallback']
    error = next(e for e in r['events'] if e['reason'] == 'retire')
    assert error['saved_diis'] > 0
    trial = next(t for t in r['history'] if t['macro'] == error['macro'])
    assert trial['kind'] == 'aodiis'


@pytest.mark.parametrize('enable', [False, True])
def test_plateau_restarts_before_single_camp_king(enable):
    result = smartscf.kernel(reference('RHF'), start='ao', method='diis',
                             max_macro=32, max_first_order=.0001, fallback=False,
                             camp_king=enable)
    steps = [t for t in result['history'] if t['kind'] == 'camp_king']
    actions = [e['reason'] for e in result['events'] if e['reason'] in ('relaunch', 'rescue')]
    assert actions == (['relaunch', 'rescue'] if enable else ['relaunch'])
    if enable:
        assert len(steps) == 1 and steps[0]['accepted'] and steps[0]['scale'] == 1.
        assert result['macro'] == 32 and result['status'] == 'macro_limit'
    else:
        assert not steps and result['status'] == 'stagnation'


def test_camp_king_rejection_restores_orbitals_and_pcm(monkeypatch):
    mf = reference('RHF', pcm=True)
    c, occ = trah._guess(mf, None)
    dm = mf.make_rdm1(c, occ)
    energy = mf.energy_tot(dm=dm)
    solvent = mf.scf_summary['e_solvent']

    def uphill(point, fock, bound):
        return .0001*point.g/point.norm, {}

    monkeypatch.setattr(ao, '_direction', uphill)
    r = smartscf.kernel(mf, start='ao', method='diis', mo_coeff=c, mo_occ=occ, fallback=False)
    assert r['status'] == 'no_descent' and not mf.converged
    assert r['macro'] == 0 and r['rejected'] == 7 and r['fock_builds'] == 9
    assert [v['scale'] for v in r['history']] == [2.**-i for i in range(7)]
    assert all(v['kind'] == 'camp_king' and v['trial'] > energy for v in r['history'])
    np.testing.assert_allclose(mf.make_rdm1(), dm, atol=1.e-11, rtol=0.)
    assert abs(mf.e_tot-energy) < 1.e-11
    assert abs(mf.scf_summary['e_solvent']-solvent) < 1.e-11


@pytest.mark.parametrize('system', ['h2', 'n2'])
def test_native_gradient_converged_saddle_and_recovery(system):
    archive = json.loads(control.DATA.read_text())
    assert dict(control.inputs()) == archive['inputs']
    assert archive['rows']['rhf'] == archive['rows']['rhf_alias']
    assert archive['rows']['feo']['status'] == 'MAXITER'
    row = archive['rows'][system]
    r = control.native(system, row)
    assert abs(r['delta_orca']) < 1.e-8 and r['gradient'] < 1.e-7
    assert r['curvature'][0] < -.5 and abs(r['curvature'][0]-r['finite']) < 5.e-7
    assert max(r['delta_plus'], r['delta_minus']) < -3.e-5
    assert r['status'] == 'converged' and r['saddles'] > 0
    assert r['followed_energy'] < r['energy']-.1
    mf, c, occ = control.native_orbitals(system, row)
    kwargs = dict(mo_coeff=c, mo_occ=occ, start='ao', method='diis',
                  conv_tol_grad=1.e-7, fallback=False)
    assert smartscf.kernel(mf, **kwargs)['status'] == 'unstable'
    assert smartscf.kernel(mf, **kwargs, check=False)['converged']


def test_opening_validation():
    for kwargs in (dict(start='local', method='diis'), dict(max_first_order=0.),
                   dict(max_first_order=np.nan), dict(camp_king=1)):
        with pytest.raises(ValueError):
            smartscf.kernel(reference('RHF'), **kwargs)
    with pytest.raises(NotImplementedError, match='RHF'):
        smartscf.kernel(reference('ROHF'), start='ao')
