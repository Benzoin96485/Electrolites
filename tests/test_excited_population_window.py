"""Canonical selection and local charge probes for closed-shell excited states."""
from copy import copy
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf

from benchmarks import excited_population_ecp as ecp
from benchmarks import excited_population_window as native
from benchmarks import td_window_grad as b
from benchmarks.triplet_grad import _polish
from electrolites import cis_d, dh_td, excited_population as ep, td_window_grad, triplet_grad
from test_excited_population_ecp import METHODS, compact, site_matrix


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=b.ATOMS['water'], basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    _polish(mf)
    return mf


@pytest.mark.parametrize('tda', [True, False])
@pytest.mark.parametrize('singlet', [True, False])
@pytest.mark.parametrize('frozen', [1, [1, 2, 3, 4, 11, 12]])
def test_frozen_equivalence(water, tda, singlet, frozen):
    td = (water.TDA() if tda else water.TDHF()).set(
        nstates=3, conv_tol=1.e-9, singlet=singlet, lindep=1.e-18, max_cycle=100)
    if frozen == 1:
        selected = cis_d.solve_frozen(td, frozen, solver='dense')
        bounds = (1, -1, -1, -1)
    else:
        selected = copy(td).set(frozen=frozen).run()
        bounds = (0, 0, 5, 10)
    roots = ep.solve_window(td, orbwin=bounds)
    ref = ep.densities(selected, 2)
    a = ep.densities(selected, 2, relaxed=True)
    b = ep.densities(roots, 2, relaxed=True)
    assert a['window']['occupied'] == roots.occupied
    assert a['window']['virtual'] == roots.virtual
    for key in ('attachment', 'detachment', 'difference', 'unrelaxed', 'transition'):
        assert_allclose(a[key], ref[key], atol=2.e-13, rtol=0.)
    for key in ('orbital_response', 'relaxed', 'unrelaxed'):
        assert_allclose(a[key], b[key], atol=2.e-8, rtol=0.)
    assert td.xy is None and td.frozen is None


def test_selected_order_and_spin(water, monkeypatch):
    td = water.TDHF().set(nstates=3, singlet=False, conv_tol=1.e-10, lindep=1.e-18)
    opts = b.selection('mask')
    roots = dh_td.solve_window(td, **opts)
    other = ep.solve_window(td, occupied=opts['occupied'][::-1],
                            virtual=opts['virtual'][::-1], pair_mask=opts['pair_mask'][::-1, ::-1],
                            solver='iterative')
    expanded = b._for_matching(roots)
    fixed = ep.densities(expanded, 2)
    grad = td_window_grad.analyze(roots, 2)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected nuclear gradient evaluation')

    monkeypatch.setattr(triplet_grad, '_result', forbid)
    a = ep.densities(roots, 2, relaxed=True)
    w = a['window']
    assert w['complement_residual'] > .001
    assert max(a['root_residual'], w['canonical_residual']) < 1.e-9
    assert w['pair_count'] == 8
    assert min(w['occupied_response_norm'], w['virtual_response_norm']) > 1.e-5
    for key in ('transition', 'attachment', 'detachment', 'difference', 'unrelaxed'):
        assert_allclose(a[key], fixed[key], atol=1.e-12, rtol=0.)
    assert_allclose(a['relaxed'].sum(0), grad['density'], atol=1.e-12, rtol=0.)
    w['pair_mask'][:] = False
    np.testing.assert_array_equal(roots.pair_mask, opts['pair_mask'])

    def population(x):
        return ep.analyze(x, 2, methods=METHODS, relaxed=True, level=2)

    p = population(roots)
    q = population(other)
    assert p['window']['virtual'] == roots.virtual
    for method in METHODS:
        for key in ('charges', 'delta_charges', 'attachment', 'detachment',
                    'orbital_response_charges'):
            assert_allclose(q[method][key], p[method][key], atol=1.e-8, rtol=0.)
        assert_allclose(q[method]['transition'], 0., atol=1.e-13)
        assert_allclose(abs(q[method]['transition_spin']), abs(p[method]['transition_spin']),
                        atol=1.e-8, rtol=0.)
    assert td.xy is None


def site_operator(mol, method, grid, atom=0):
    if method == 'hirshfeld':
        return site_matrix(mol, 'orca7', grid)
    s = mol.intor_symmetric('int1e_ovlp')
    start, stop = mol.aoslice_by_atom()[atom, 2:]
    p = np.diag(np.isin(np.arange(mol.nao), np.arange(start, stop)))
    if method == 'mulliken':
        return .5*(p@s+s@p)
    eig, v = np.linalg.eigh(s)
    root = (v*np.sqrt(eig)) @ v.T
    return root @ p @ root


@pytest.mark.parametrize('case,point,method', [
    ('mask-hf-s1-td-opt', False, 'lowdin'), ('mask-hf-s1-td-opt', True, 'hirshfeld'),
    ('both-hf-t1-tda-eq', True, 'mulliken'), ('virtual-pbe0-s1-tda-eq', False, 'hirshfeld'),
    ('mask-pbe0-s2-td-vac', False, 'lowdin'), ('mask-tpssh-t1-tda-vac', False, 'mulliken'),
    ('mask-pbe-s1-td-vac', False, 'hirshfeld'), ('core-cam-t1-td-vac', False, 'lowdin'),
    ('teh2-hf-s1-tda-vac', False, 'mulliken'), ('teh2-hf-s1-td-vac', False, 'lowdin'),
    ('teh2-hf-t1-td-vac', False, 'hirshfeld'), ('vlow-hf-s1-tda-vac', False, 'mulliken'),
    ('compact-pbe0-s1-td-vac', False, 'hirshfeld')])
def test_field(case, point, method):
    window, xc, target, kind, regime = case.split('-')
    if window in ('teh2', 'vlow'):
        mol = ecp.molecule('teh2')
    elif window == 'compact':
        mol = compact(0)
    else:
        mol = gto.M(atom=b.ATOMS['water'], basis='6-31g', verbose=0)
    state = int(target[1])
    grid = dft.gen_grid.Grids(mol)
    grid.level = 1
    grid.radi_method = dft.radi.gauss_chebyshev
    grid.build(with_non0tab=False)
    atom = 2 if window == 'vlow' else 0
    op = site_operator(mol, method, grid, atom)
    s = mol.intor_symmetric('int1e_ovlp')

    def solve(field):
        singlet, tda = target[0] == 's', kind == 'tda'
        if not mol.has_ecp():
            return b.solve(mol, xc, singlet, tda, regime, window=window, level=0, point=point,
                           perturbation=field*op)
        mf = scf.RHF(mol) if xc == 'hf' else dft.RKS(mol, xc=xc)
        if xc != 'hf':
            mf.grids.level = 0
            mf.small_rho_cutoff = 0.
        h = mf.get_hcore()+field*op
        mf.get_hcore = lambda *args: h
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
        assert mf.converged
        _polish(mf, tol=1.e-12)
        if window == 'compact':
            td = mf.TDDFT().set(nstates=3, conv_tol=1.e-9)
            return ep.solve_window(td, occupied=[2, 1], virtual=[5, 3, 4],
                                   pair_mask=[[True, False, True], [False, True, True]])
        td = mf.TDA() if tda else mf.TDHF()
        return ep.solve_window(td.set(nstates=4, conv_tol=1.e-9, singlet=singlet),
                               orbwin=native.WINDOWS['vlow' if window == 'vlow' else 'both'][0])

    def transition(roots):
        t = ep.densities(roots, state)['transition']
        return t/np.sqrt(np.sum(t*(s@t@s)))

    center = solve(0.)
    x = ep.analyze(center, state, methods=method, grids=grid, relaxed=True, proatoms='orca7')
    if regime != 'vac':
        assert x['cpcm']['equilibrium'] == (regime == 'eq')
        assert x['cpcm']['solute_potential'] == ('point' if point else 'gaussian')
    predicted = mol.atom_charge(atom)-x[method]['charges'][atom]
    metric = s@transition(center)@s
    energies = []
    h = 1.e-5 if window == 'vlow' else 4.e-5
    for f in (h, -h, h/2, -h/2):
        trial = solve(f)
        assert abs(np.sum(metric*transition(trial))) > .999
        energies.append(trial._scf.e_tot+trial.e[state-1])
    a, z, c, d = energies
    fd = (8*(c-d)-(a-z))/(6*h)
    print(case, point, method, abs(predicted-fd), mol.atom_charge(atom)-fd)
    assert abs(predicted-fd) < 2.e-7


def test_guardrails(water):
    td = water.TDA().set(nstates=3)
    opts = b.selection('mask')
    x = ep.solve_window(td, **opts)
    x.xy[0][0][0, 1] = .1
    with pytest.raises(ValueError, match='outside pair_mask'):
        ep.densities(x)
    x = ep.solve_window(td, **opts)
    x.e[0] *= 1.03
    with pytest.raises(RuntimeError, match='residual'):
        ep.densities(x, relaxed=True)
    x.e[0] = x.e[1]
    with pytest.raises(NotImplementedError, match='degenerate TD'):
        ep.densities(x, relaxed=True)
    x = ep.solve_window(td, **opts)
    x._td._scf = copy(water)
    with pytest.raises(ValueError, match='original SCF'):
        ep.analyze(x, relaxed=True)
    mf = copy(water)
    mf.mo_energy = mf.mo_energy.copy()
    x = ep.solve_window(mf.TDA(), **opts)
    mf.mo_energy[0] += .01
    with pytest.raises(ValueError, match='canonical Fock'):
        ep.densities(x, relaxed=True)
    stale = b.solve(water.mol, 'hf', True, False, 'opt', point=True)
    stale._td.with_solvent.eps += .5
    stale._td.with_solvent.build()
    with pytest.raises(ValueError, match='recompute'):
        ep.densities(stale, relaxed=True)


def test_ecp_degenerate_boundary():
    mf = scf.RHF(ecp.molecule('rbh')).run(conv_tol=1.e-12)
    _polish(mf, tol=2.e-12)
    td = mf.TDA().set(nstates=1)
    x = ep.solve_window(td, occupied=[2, 3, 4], virtual=[5, 6, 7])
    with pytest.raises(NotImplementedError, match='degenerate occupied'):
        ep.densities(x, relaxed=True)
    with pytest.raises(NotImplementedError, match='degenerate occupied'):
        td_window_grad.analyze(x)
    full = td_window_grad.solve_window(td)
    assert np.isfinite(td_window_grad.kernel(full)).all()


def test_orca_teh2_windows():
    with np.load(native.DATA) as data:
        cases = json.loads(str(data['cases']))
        decks = dict(native.inputs())
        assert {k for row in cases.values() for k in row['probes']} == decks.keys()
        assert len(decks) == 52
        for key, row in cases.items():
            assert row['input'] == decks[key]
            assert tuple(row['orbwin']) == native.WINDOWS[key.split('-')[-1]][0]
            for job in row['probes'].values():
                assert job['weight'] > .95 and job['gap'] > .007
                assert job['residual'] < 1.e-10 and abs(job['scf']) < 3.e-9
        results = list(native.audit_ecp(data))
        for row in results:
            assert row['unrelaxed_density'] < 3.e-9
            assert row['dipole_fd_error'] < 4.e-6
            assert row['native_fd_error'] > (.2 if row['name'].endswith('vlow') else .007)
            assert row['predicted_density_error'] < 1.e-7
            for method in METHODS:
                assert row['unrelaxed_'+method+'_charges'] < 2.e-9
                assert row[method+'_predicted_error'] < 3.e-8
        assert max(r['mulliken_error'] for r in results) > .088


def test_orca_all_electron_windows():
    rows = list(native.audit_all_electron(['hcn10/hf-t1-vac', 'vlow/hf-t1-vac']))
    assert len(rows) == 2
    for row in rows:
        assert row['dipole_fd_error'] < 2.e-7
        assert row['native_fd_error'] > .008
        for method in METHODS:
            assert row[method+'_predicted_error'] < 1.e-7
