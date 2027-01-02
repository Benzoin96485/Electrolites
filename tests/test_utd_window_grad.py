"""Nuclear derivatives of spin-selected UHF and UKS excitations."""
from copy import copy
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks import utd_cpcm as b, utd_window_grad as native
from benchmarks.td_pair_mask import selection
from benchmarks.td_window_grad_orca import _slopes
from benchmarks.triplet_grad import _polish
from electrolites import excited_population as ep, td_window_grad, utd_cpcm
from electrolites import utd_window_grad as u


def _transition(td, state):
    t = ep.densities(td, state)['transition']
    s = td._scf.get_ovlp()
    return t/np.sqrt(np.sum(t*(s@t@s)))


def direction(mol, solve, state=1, h=.0005):
    td = solve(mol)
    g = u.analyze(td, state)
    d = ep.densities(td, state, relaxed=True)
    assert_allclose(g['density'], d['relaxed'], atol=1.e-9, rtol=0.)
    assert_allclose(g['gradient'].sum(0), 0., atol=1.e-8)
    assert max(g['root_residual'], g['orbital_residual'], g['canonical_residual']) < 1.e-8
    assert g['complement_residual'] > .001
    assert g['pairs_by_spin'] == d['window']['pairs_by_spin']
    assert abs(g['energy']-td._scf.e_tot-td.e[state-1]) < 1.e-12
    axis = np.random.default_rng(54).normal(size=g['gradient'].shape)
    axis /= np.linalg.norm(axis)
    analytic = float(np.sum(g['gradient']*axis))
    t = _transition(td, state)
    energies = []
    for factor in native.FACTORS:
        moved = mol.set_geom_(mol.atom_coords()+h*factor*axis, unit='Bohr', inplace=False)
        alt = solve(moved)
        cross = gto.intor_cross('int1e_ovlp', mol, moved)
        metric = cross.T @ t @ cross
        scores = np.array([abs(np.sum(metric*_transition(alt, k+1))) for k in range(len(alt.e))])
        assert scores[state-1] > .995 and np.delete(scores, state-1).max() < .5
        if g['cpcm'] is not None:
            assert_allclose(alt._td.with_solvent.surface['gslice_by_atom'],
                            td._td.with_solvent.surface['gslice_by_atom'])
        energies.append(alt._scf.e_tot+alt.e[state-1])
    slopes, estimate = _slopes(energies, h)
    print('axis', analytic, *slopes, estimate, abs(analytic-estimate))
    return g, abs(analytic-estimate)


@pytest.mark.parametrize('method,tda,regime,state', [
    ('uhf', False, 'vac', 1), ('uhf', True, 'inactive', 2),
    ('pbe0', False, 'vac', 1), ('tpss', True, 'vac', 1),
    ('pbe', False, 'opt', 1), ('uhf', True, 'point', 1),
    ('uhf', False, 'eq', 2), ('cam', True, 'opt', 1)])
def test_moving_masks_and_surface(method, tda, regime, state):
    mol = b.molecule(basis='6-31g')
    opts = selection(1)
    if regime == 'inactive':
        opts['pair_mask'][1][:] = False

    def solve(mol):
        return b.solve(mol, method, tda=tda, roots=3, window=opts,
                       eps=None if regime in ('vac', 'inactive') else 80.,
                       equilibrium=regime == 'eq', point=regime == 'point')
    g, err = direction(mol, solve, state)
    assert err < 1.e-7
    assert g['pairs_by_spin'] == (6, 0 if regime == 'inactive' else 6)
    if regime == 'inactive':
        assert abs(g['orbital_response'][1]).max() > 1.e-5
        assert g['beta']['occupied_min_gap'] is None
    if regime in ('opt', 'eq', 'point'):
        assert g['cpcm']['equilibrium'] == (regime == 'eq')
        assert (g['cpcm']['solute_potential'] == 'point') == (regime == 'point')


@pytest.mark.parametrize('tda', [True, False])
def test_closed_shell_limit(tda):
    water = scf.RHF(b.molecule('water', basis='6-31g')).run(conv_tol=1.e-12)
    _polish(water, tol=2.e-12)
    uhf = water.to_uhf()
    opts = dict(occupied=[4, 2], virtual=[5, 9, 6],
                pair_mask=[[True, False, True], [False, True, True]])
    spin = {k: (v, v) for k, v in opts.items()}
    both = u.solve_window((uhf.TDA() if tda else uhf.TDHF()).set(nstates=8), **spin)
    for singlet in (True, False):
        driver = water.TDA() if tda else water.TDHF()
        one = td_window_grad.solve_window(driver.set(nstates=4, singlet=singlet), **opts)
        for state, energy in enumerate(one.e, 1):
            i = int(np.argmin(abs(both.e-energy)))
            assert abs(both.e[i]-energy) < 1.e-10
            assert_allclose(u.kernel(both, i+1), td_window_grad.kernel(one, state),
                            atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('tda,eps,frozen', [(True, None, None), (False, 80., 1),
                                          (True, 80., ([0, 6], [0, 5]))])
def test_native_frozen_or_full(tda, eps, frozen):
    td = b.solve(b.molecule(), tda=tda, eps=eps, frozen=frozen, roots=2)
    if frozen is None:
        opts = {}
    else:
        keep = td.get_frozen_mask()
        opts = dict(occupied=[np.flatnonzero((occ > 0) & mask)
                              for occ, mask in zip(td._scf.mo_occ, keep)],
                    virtual=[np.flatnonzero((occ == 0) & mask)
                             for occ, mask in zip(td._scf.mo_occ, keep)])
    driver = copy(td)
    driver.xy = driver.e = driver.frozen = None
    projected = u.solve_window(driver, **opts)
    assert_allclose(projected.e, td.e, atol=1.e-9, rtol=0.)
    g = u.analyze(td)
    assert_allclose(u.kernel(projected), g['gradient'], atol=1.e-9, rtol=0.)
    assert_allclose(utd_cpcm._analyze(td, 1)['gradient'], g['gradient'], atol=1.e-9, rtol=0.)
    assert td.frozen == frozen


def test_guards():
    mol = b.molecule(basis='6-31g')
    td = b.solve(mol, tda=True, eps=None, roots=2, window=selection(1))
    for opts in (dict(canonical_tol=-1), dict(max_memory=np.nan), dict(root_tol=True),
                 dict(state=0), dict(max_cycle=0), dict(grid_response=1)):
        with pytest.raises(ValueError):
            u.analyze(td, **opts)
    with pytest.raises(MemoryError):
        u.analyze(td, max_memory=1.e-6)
    with pytest.raises(NotImplementedError, match='different pair'):
        u.analyze(td, gap_tol=10.)
    td.e[0] *= 1.01
    with pytest.raises(RuntimeError, match='residual'):
        u.analyze(td)
    td.e[0] = td.e[1]
    with pytest.raises(NotImplementedError, match='degenerate'):
        u.analyze(td)
    td.converged[0] = False
    with pytest.raises(ValueError, match='converge'):
        u.analyze(td)
    td = b.solve(mol, tda=True, point=True, roots=2, window=selection(1))
    td._td.with_solvent.eps += .1
    td._td.with_solvent.build()
    with pytest.raises(ValueError, match='recompute'):
        u.analyze(td)
    mf = scf.RHF(b.molecule('water')).run()
    with pytest.raises(NotImplementedError, match='unrestricted'):
        u.solve_window(mf.TDA())


def test_native_archive():
    data = json.loads(native.DATA.read_text())
    assert data['step_bohr'] == native.STEP
    jobs = {k: p for row in data['cases'].values() for k, p in row['probes'].items()}
    assert jobs.keys() == dict(native.inputs()).keys() and len(jobs) == 84
    assert min(p['gap'] for p in jobs.values()) > .043
    assert min(p['overlap'] for p in jobs.values()) > .99999
    assert max(abs(p['scf']) for p in jobs.values()) < 1.6e-9
    for key, row in data['cases'].items():
        assert all(p['pair'] == jobs[key]['pair'] and p['mult'] == jobs[key]['mult']
                   for p in row['probes'].values())
    rows = list(native.audit(data))
    for row in rows:
        assert abs(row['energy_error']) < 3.e-10
        assert row['analytic_error'] < 2.e-7
        assert row['native_error'] > 5.e-4
        assert row['predicted_error'] < 3.e-9
    assert max(r['native_error'] for r in rows) > .00487
