"""Independent spin fields and couplings of selected UHF/UKS singles."""
from copy import copy
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, scf

from benchmarks import utd_cpcm as b, utd_population as full
from benchmarks import utd_population_window as native
from benchmarks.td_pair_mask import selection
from benchmarks.triplet_grad import _polish
from electrolites import cis_d, excited_population as ep
from test_excited_population_ecp import compact
from test_excited_population_window import site_operator


@pytest.fixture(scope='module')
def nh2():
    mf = scf.UHF(b.molecule(basis='6-31g')).run(conv_tol=1.e-12)
    _polish(mf, tol=2.e-12)
    return mf


@pytest.mark.parametrize('tda', [True, False])
@pytest.mark.parametrize('count', [True, False])
def test_native_mask_limit(nh2, tda, count):
    td = (nh2.TDA() if tda else nh2.TDHF()).set(nstates=3, conv_tol=1.e-10)
    if count:
        frozen = 1
        opts = dict(orbwin=((1, -1, -1, -1),)*2)
    else:
        opts = selection(1)
        opts.pop('pair_mask')
        frozen = [sorted(set(range(nh2.mol.nao))-set(i)-set(a))
                  for i, a in zip(opts['occupied'], opts['virtual'])]
    # Build explicit UHF A,B independently of the projected gen_vind.
    native_td = full.dense(nh2, tda, frozen, nroots=3)
    roots = ep.solve_window(td, **opts)
    assert_allclose(roots.e, native_td.e, rtol=0., atol=2.e-10)
    for state in (1, 2):
        ref = ep.densities(native_td, state, relaxed=True)
        got = ep.densities(roots, state, relaxed=True)
        for key in ('ground', 'unrelaxed', 'attachment', 'detachment', 'difference',
                    'orbital_response', 'relaxed'):
            assert_allclose(got[key], ref[key], rtol=0., atol=1.e-9)
    assert td.xy is None and td.frozen is None


def test_permuted_mask(nh2):
    td = nh2.TDHF().set(nstates=3, conv_tol=1.e-10, lindep=1.e-18)
    opts = selection(1)
    roots = cis_d.solve_window(td, **opts)
    permuted = {key: tuple(x[::-1, ::-1] if key == 'pair_mask' else x[::-1] for x in block)
                for key, block in opts.items()}
    other = ep.solve_window(td, **permuted, solver='iterative')
    a = ep.densities(roots, 2, relaxed=True)
    other_d = ep.densities(other, 2, relaxed=True)
    w = a['window']
    assert w['pairs_by_spin'] == (6, 6)
    assert w['pair_count'] == 12
    assert w['complement_residual'] > .01
    for spin, mask in zip(('alpha', 'beta'), w['pair_mask']):
        assert min(w[spin]['occupied_response_norm'], w[spin]['virtual_response_norm']) > 1.e-8
        mask[:] = False
    for actual, expected in zip(roots.pair_mask, opts['pair_mask']):
        np.testing.assert_array_equal(actual, expected)
    assert max(a['root_residual'], a['orbital_residual'], w['canonical_residual']) < 1.e-8
    for key in ('attachment', 'detachment', 'difference', 'relaxed', 'orbital_response'):
        assert_allclose(other_d[key], a[key], atol=1.e-9, rtol=0.)
    overlap = nh2.get_ovlp()
    for key in ('difference', 'orbital_response'):
        assert_allclose(np.einsum('sij,ij->s', a[key], overlap), 0., atol=1.e-11)
    assert_allclose(abs(a['transition']), abs(other_d['transition']), atol=1.e-9, rtol=0.)


def _controls(case):
    if case.startswith(('teh2p-', 'nh2-')):
        return native.molecule(case), lambda field: native.solve(case, field=field)
    tag, xc, mode, regime = case.split('-')
    if tag == 'ecp':
        mol = compact(1)
        opts = dict(occupied=([3, 1], [2, 0]), virtual=([4, 6], [4, 3, 5]),
                    pair_mask=([[True, True], [False, True]],
                               [[True, False, True], [False, True, True]]))
    else:
        mol = b.molecule(basis='6-31g')
        opts = selection(1)
        if tag == 'inactive':
            opts['pair_mask'][1][:] = False

    def solve(field):
        return b.solve(mol, xc, tda=mode == 'tda', eps=None if regime == 'vac' else 80.,
                       equilibrium=regime == 'eq', point=regime == 'point',
                       window=opts, roots=3, probe=field)
    return mol, solve


@pytest.mark.parametrize('case,method,atom', [
    ('mask-uhf-td-vac', 'lowdin', 0),
    ('inactive-uhf-tda-vac', 'mulliken', 1),
    ('mask-pbe0-td-vac', 'hirshfeld', 0),
    ('mask-tpss-tda-vac', 'mulliken', 1),
    ('mask-pbe-td-opt', 'lowdin', 0),
    ('mask-uhf-tda-point', 'hirshfeld', 0),
    ('mask-uhf-td-eq', 'mulliken', 1),
    ('ecp-pbe0-td-vac', 'hirshfeld', 0),
    ('nh2-rpa-both', 'mulliken', 0),
    ('teh2p-rpa-both', 'mulliken', 1),
    ('teh2p-rpa-vlow', 'mulliken', 1)])
def test_charge_and_spin_fields(case, method, atom):
    mol, solve = _controls(case)
    grid = dft.gen_grid.Grids(mol)
    grid.level = 1
    grid.radi_method = dft.radi.gauss_chebyshev
    grid.build(with_non0tab=False)
    op = site_operator(mol, method, grid, atom)
    s = mol.intor_symmetric('int1e_ovlp')
    center = solve(None)
    p = ep.analyze(center, methods=method, relaxed=True, grids=grid, proatoms='orca7')
    x = p[method]
    if case.startswith('inactive'):
        d = ep.densities(center, relaxed=True)
        assert d['window']['pairs_by_spin'] == (6, 0)
        assert np.count_nonzero(d['transition'][1]) == 0
        assert abs(d['orbital_response'][1]).max() > 1.e-4
    if case.endswith(('point', 'eq', 'opt')):
        assert p['cpcm']['equilibrium'] == case.endswith('eq')
        assert (p['cpcm']['solute_potential'] == 'point') == case.endswith('point')
    assert_allclose(x['delta_charges'], x['charges']-x['ground_charges'], atol=1.e-12)
    assert_allclose(x['delta_spin'], x['spin']-x['ground_spin'], atol=1.e-12)

    def transition(td):
        t = ep.densities(td)['transition']
        return t/np.sqrt(np.sum(t*(s@t@s)))

    metric = s@transition(center)@s
    h = 4.e-6 if case.endswith('vlow') else 4.e-5
    for perturbation, predicted in ((op, mol.atom_charge(atom)-x['charges'][atom]),
                                    (np.stack((op, -op)), x['spin'][atom])):
        energies = []
        for step in (h, -h, .5*h, -.5*h):
            td = solve(step*perturbation)
            assert abs(np.sum(metric*transition(td))) > .999
            energies.append(td._scf.e_tot+td.e[0])
        a, z, c, d = energies
        numerical = (8*(c-d)-(a-z))/(6*h)
        print(case, method, perturbation.ndim, abs(numerical-predicted), numerical, predicted)
        assert abs(numerical-predicted) < (3.e-6 if case.endswith('vlow') else 2.e-7)


def test_spin_window_guards(nh2):
    td = nh2.TDA().set(nstates=2)
    opts = selection(1)
    with pytest.raises(ValueError, match='orbwin'):
        ep.solve_window(td, orbwin=(1, -1, -1, -1))
    with pytest.raises(ValueError, match='orbwin'):
        ep.solve_window(td, orbwin=(None, None), **opts)
    x = ep.solve_window(td, **opts)
    x.xy[0][0][1][0, 0] = .1
    with pytest.raises(ValueError, match='outside pair_mask'):
        ep.densities(x)
    x = ep.solve_window(td, **opts)
    x._occ[1, 0] = 0
    with pytest.raises(ValueError, match='occupations changed'):
        ep.densities(x, relaxed=True)
    mf = copy(nh2)
    mf.mo_energy = mf.mo_energy.copy()
    x = ep.solve_window(mf.TDA(), **opts)
    mf.mo_energy[1, 0] += .001
    with pytest.raises(ValueError, match='canonical Fock'):
        ep.densities(x, relaxed=True)
    x = ep.solve_window(td, **opts)
    x.e[0] *= 1.03
    with pytest.raises(RuntimeError, match='residual'):
        ep.densities(x, relaxed=True)
    x.e[0] = x.e[1]
    with pytest.raises(NotImplementedError, match='degenerate'):
        ep.densities(x, relaxed=True)
    x = b.solve(nh2.mol, window=opts, point=True, tda=True)
    x._td.with_solvent.eps += .1
    x._td.with_solvent.build()
    with pytest.raises(ValueError, match='recompute'):
        ep.densities(x, relaxed=True)


@pytest.mark.parametrize('tda', [True, False])
def test_closed_shell_limit(tda):
    water = scf.RHF(b.molecule('water', basis='6-31g')).run(conv_tol=1.e-12)
    _polish(water, tol=2.e-12)
    uhf = water.to_uhf()
    opts = dict(occupied=[4, 2], virtual=[5, 9, 6],
                pair_mask=[[True, False, True], [False, True, True]])
    spin = {k: (v, v) for k, v in opts.items()}
    ut = ep.solve_window((uhf.TDA() if tda else uhf.TDHF()).set(nstates=8), **spin)
    matched = []
    for singlet in (True, False):
        driver = water.TDA() if tda else water.TDHF()
        rt = ep.solve_window(driver.set(nstates=4, singlet=singlet), **opts)
        for state, energy in enumerate(rt.e, 1):
            i = int(np.argmin(abs(ut.e-energy)))
            assert abs(ut.e[i]-energy) < 1.e-10
            matched.append(i)
            a = ep.densities(rt, state, relaxed=True)
            bspin = ep.densities(ut, i+1, relaxed=True)
            assert_allclose(bspin['relaxed'], a['relaxed'], atol=1.e-9, rtol=0.)
            assert_allclose(bspin['unrelaxed'], a['unrelaxed'], atol=1.e-9, rtol=0.)
            assert_allclose(abs(bspin['transition']), abs(a['transition']), atol=1.e-9, rtol=0.)
    assert sorted(matched) == list(range(8))


def test_native_archive():
    with np.load(native.DATA) as data:
        cases = json.loads(str(data['cases']))
        decks = dict(native.inputs())
        assert len(cases) == 8 and len(decks) == 104
        assert {k for row in cases.values() for k in row['probes']} == decks.keys()
        for key, row in cases.items():
            assert row['input'] == decks[key]
            system, _, tag = key.split('-')
            assert tuple(map(tuple, row['orbwin'])) == native.WINDOWS[system][tag]
            for probe in row['probes'].values():
                assert probe['overlap'] > .9998 and probe['gap'] > .00072
                assert abs(probe['scf']) < 2.e-9 and probe['residual'] < 1.e-10
        rows = list(native.audit(data))
        for row in rows:
            assert row['excitation'] < 2.e-9
            assert row['unrelaxed_density'] < 4.e-8
            assert row['dipole_fd_error'] < 3.e-5
            assert row['native_fd_error'] > .01
            assert row['source_error'] < 3.e-7
            assert row['predicted_density_error'] < 8.e-6
            for method in b.PARTITIONS:
                for key in ('charges', 'spin'):
                    assert row['unrelaxed_'+method+'_'+key] < 2.e-8
                    prediction = row['predicted_'+method+'_'+key]
                    assert prediction < (5.e-9 if row['name'].startswith('nh2') else 5.e-6)
        assert max(row['native_fd_error'] for row in rows) > 5.
        assert max(row['relaxed_mulliken_spin'] for row in rows) > 1.9
