"""Spin-resolved fragment triples and fixed-branch energy derivatives."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto

from benchmarks import dlpno_fragment_utriples as b
from benchmarks import dlpno_fragment_utriples_orca as native
from electrolites import dlpno_field


def _assert(left, right, tol=2.e-10):
    np.testing.assert_allclose(left, right, atol=tol, rtol=0.)


def _fd(s, opts, keys, mode, analytical, *, canonical=False, tol=5.e-9):
    rows = list(b.derivatives(s, opts, keys, mode, b.STEPS[mode][:2], compare=canonical))
    actual = (4*rows[1][1]-rows[0][1])/3
    if canonical:
        analytical = np.tile(analytical, 2)
    _assert(actual, analytical, tol)


def _project(field, mol, mode):
    v, _, axis = b.fields.perturbation(mol, mode)
    return field.dipole() @ axis if axis is not None else field.contract(v, spin=mode == 'spin')


@pytest.mark.parametrize('kind,level', [('rohf', 't0'), ('qro', 't1')])
def test_reconverged_mixed_fragment_terms(kind, level):
    mol, opts = b.problem('mixed', kind)
    s = b.solve(mol, opts, kind=kind, level=level)
    signature = b.rhf.topology(s)
    plan = s.fragment_plan
    assert len(s.sot) > len(s.trip) > 1
    assert len(plan.screen_triplets) > len(s.trip)
    assert abs(s.e['t_screened']) > 1.e-10
    assert any(not strong for strong in s.strong)
    for ranks in plan.tno_ranks.values():
        np.testing.assert_equal(ranks[:, 1], ranks[:, 0]+1)
    keys = [('total', None), ('triples', None), ('t_screened', None), ('triples', (1, 0, 0))]
    if level == 't1':
        assert any(signature['triple_links'])
        assert np.any(plan.tno_ranks['fine'] != plan.tno_ranks['iteration'])
        assert abs(s.e['t_iter']-s.e['t0_crude']) > 1.e-11
        keys.extend([('iterative_correction', None), ('iterative_correction', (1, 0, 0))])
    expected = b.spatial.energies(s, keys)
    g = s.nuc_grad_method(integral_backend='local', ri_backend='cpu')
    total = g.kernel()
    rows = [total[2]]
    _assert(total.sum(axis=0), 0., 1.e-9)
    for i, (name, key) in enumerate(keys[1:], 1):
        rows.append(g.triple_kernel(key, [2], term=None if name == 'triples' else name)[0])
        _assert(g.energy, expected[i])
        assert g.diagnostics['fragments']['max_triples_error'] < 1.e-10
    pair = g.fragment_kernel(atmlst=[2])
    ref = g.fragment_kernel(atmlst=[2], term='reference')
    _assert(total[[2]], pair+ref+rows[1])
    _fd(s, opts, keys, 'geometry', np.stack(rows) @ b.spatial.direction(mol)[2])
    densities = [dlpno_field.kernel(s, term=t, triple=k) for t, k in keys]
    _assert([d.energy for d in densities], expected)
    for d in densities:
        _assert(d.diagnostics['electron_error'], 0.)
        _assert(d.spin_dm.sum(axis=0), d.dm)
    _assert(densities[0].spin_dm, dlpno_field.kernel(s, integral_backend='dense').spin_dm)
    corr = dlpno_field.kernel(s, term='correlation')
    _assert(corr.spin_dm, dlpno_field.kernel(s, term='pairs').spin_dm+densities[1].spin_dm)
    for mode in ('electric', 'spin'):
        _fd(s, opts, keys, mode, [_project(d, mol, mode) for d in densities])
    assert b.rhf.topology(s) == signature


def test_complete_spin_sum_and_independent_df_uccsd_t():
    mol, opts = b.problem('full')
    s = b.solve(mol, opts, kind='rohf', level='t')
    assert len(s.sot) == 1 and len(s.trip) == 2
    assert s.fragment_plan.triple_terms['t0_kept'][0, 1, 1] == 0.
    assert s.fragment_plan.triple_terms['t0_kept'][0, 0, 1] < -1.e-5
    keys = [('total', None), ('triples', None)]
    _assert(b.spatial.energies(s, keys), b.canonical(s), 1.e-11)
    terms = b.spin_terms(s)
    assert set(terms) == {'AAB'}
    report = dict(case='full', kind='rohf', level='t1', comparisons={},
                  spin_terms=terms, energies=b.spatial.energies(s, keys))
    archive = Path(__file__).parents[1]/'benchmarks/data/dlpno_fragment_utriples_orca.json'
    delta = b.compare_archive(report, archive)
    assert abs(delta['ccsd']) < 2.e-10
    assert -6.4e-8 < delta['triples'] < -6.1e-8
    assert abs(delta['without_fov']) > abs(delta['triples'])
    _assert(delta['sectors']['AAB'], [delta['triples']]*2, 2.e-12)
    g = s.nuc_grad_method(level='t1')
    rows = np.vstack((g.kernel([2]), g.triple_kernel((1, 0, 0), [2])))
    _fd(s, opts, keys, 'geometry', rows @ b.spatial.direction(mol)[2], canonical=True)
    _assert(dlpno_field.kernel(s, triple=(0, 1, 1)).spin_dm, 0.)


def test_excluded_and_allowed_spin_permutations():
    mol, opts = b.problem('exclude', 'qro')
    s = b.solve(mol, opts, kind='qro', level='t1')
    full = b.solve(mol, b.problem('compact', 'qro')[1], kind='qro', level='t1', previous=s)
    assert (len(s.sot), len(full.sot)) == (6, 10)
    assert all(2 in k for row in s.fragment_plan.triple_terms.values() for k in row)
    _assert(s.e['ccsd'], full.e['ccsd'])
    terms = full.fragment_plan.triple_terms
    retained = sum(e for row in terms.values() for k, e in row.items() if 2 in k)
    # Excluding the occupied triples also removes their coupling links.
    assert abs(s.e['t']-retained) > 1.e-9
    g = s.nuc_grad_method(integral_backend='local')
    _assert(g.triple_kernel((0, 1, 0), [2]), 0.)
    _assert(dlpno_field.kernel(s, triple=(0, 0, 1)).spin_dm, 0.)


@pytest.mark.parametrize('case,ncore', [('triplet', 0), ('frozen', 1)])
def test_two_somos_and_frozen_core_spin_blocks(case, ncore):
    mol, opts = b.problem(case, 'qro')
    s = b.solve(mol, opts, kind='qro', level='t1')
    assert s.ncore == ncore and s.ns == 2 and s.qro_fock == 'spin_blocks'
    assert len(s.sot) >= 4
    for ranks in s.fragment_plan.tno_ranks.values():
        np.testing.assert_equal(ranks[:, 1], ranks[:, 0]+2)
    keys = [('total', None), ('iterative_correction', None)]
    g = s.nuc_grad_method(integral_backend='local')
    rows = np.vstack((g.kernel([2]), g.triple_kernel(term=keys[1][0], atmlst=[2])))
    _fd(s, opts, keys, 'geometry', rows @ b.spatial.direction(mol)[2], tol=1.e-8)


@pytest.mark.parametrize('count', [1, 2, 3])
def test_one_spin_limit(count):
    mol = gto.M(atom=';'.join(b.spatial.CLOSE.split(';')[:count]), spin=count,
                basis='def2-svp', verbose=0)
    _, opts = b.problem('full')
    opts['fragments'] = [[i] for i in range(count)]
    s = b.solve(mol, opts, kind='rohf', level='t1')
    g = s.nuc_grad_method(integral_backend='local')
    assert np.isfinite(g.kernel([0])).all()
    assert len(s.sot) == int(count == 3)
    t = g.triple_kernel(atmlst=[0])
    d = dlpno_field.kernel(s, term='triples')
    if count < 3:
        assert s.e['t'] == 0.
        _assert(t, 0.)
        _assert(d.spin_dm, 0.)
    else:
        assert abs(s.e['t']) > 1.e-8
        assert np.linalg.norm(t) > 1.e-9
        _assert(d.spin_dm[1], 0.)


@pytest.mark.parametrize('case', ['screen', 'off'])
def test_all_screened_or_all_excluded(case):
    mol, opts = b.problem(case)
    s = b.solve(mol, opts, kind='rohf', level='t1')
    assert len(s.trip) == 0 and not s.sot
    assert s.e['t'] == s.e['t_screened']
    assert s.fragment_plan.tno_ranks['iteration'].shape == (0, 2)
    g = s.nuc_grad_method(integral_backend='local')
    all_t = g.triple_kernel(atmlst=[2])
    _assert(all_t, g.triple_kernel(atmlst=[2], term='t_screened'))
    _assert(g.triple_kernel(atmlst=[2], term='iterative_correction'), 0.)
    d = dlpno_field.kernel(s, term='triples')
    _assert(d.spin_dm, dlpno_field.kernel(s, term='t_screened').spin_dm)
    if case == 'off':
        _assert(all_t, 0.)
        _assert(d.spin_dm, 0.)
    else:
        assert np.linalg.norm(all_t) > 1.e-7
        assert np.linalg.norm(d.spin_dm) > 1.e-7


def test_rejects_stale_stages_and_ambiguous_objectives():
    mol, opts = b.problem('mixed')
    s = b.solve(mol, opts, kind='rohf', level='t1')
    plan = s.fragment_plan
    g = s.nuc_grad_method()
    g.triple_kernel((0, 1, 0), [2])
    with pytest.raises(NotImplementedError, match='fragment'):
        s.nuc_grad_method(level='t0')
    with pytest.raises(NotImplementedError, match='Fixed PNOs'):
        g.replay(fixed_pnos=True)
    for triple in ((-1, 0, 0), (1, 1), (1, 0, True), (0, 1, 3)):
        with pytest.raises(ValueError):
            g.triple_kernel(triple, [2])
        assert g.de is None and g.energy is None
    with pytest.raises(ValueError, match='term'):
        g.triple_kernel(term='weak')
    with pytest.raises(ValueError, match='pair'):
        dlpno_field.kernel(s, triple=(0, 0, 1), pair=(0, 1))
    original = deepcopy(plan.tno_ranks)
    for stage in ('screen', 'fine', 'iteration'):
        plan.tno_ranks[stage][0, 1] += 1
        with pytest.raises(RuntimeError, match='TNO ranks changed'):
            g.kernel([2])
        assert g.de is None and g.energy is None
        plan.tno_ranks = deepcopy(original)
    s.sot.reverse()
    with pytest.raises(RuntimeError, match='spin triplets'):
        g.kernel([2])
    s.sot.reverse()
    row = plan.triple_terms['t0_kept']
    a, c = list(row)[:2]
    row[a] += 1.e-6
    row[c] -= 1.e-6
    with pytest.raises(RuntimeError, match='triples energies'):
        dlpno_field.kernel(s)


def test_rejects_frozen_amplitudes():
    mol, opts = b.problem('mixed')
    parent = b.solve(mol, dict(opts, T_CUT_ITER=1.e-3), kind='rohf', level='t1')
    assert parent._fragment_t_frozen
    with pytest.raises(RuntimeError, match='T_CUT_ITER=0'):
        parent.nuc_grad_method().kernel([2])
    with pytest.raises(RuntimeError, match='T_CUT_ITER=0'):
        dlpno_field.kernel(parent)


def test_native_control_archive():
    archive = Path(__file__).parents[1]/'benchmarks/data/dlpno_fragment_utriples_orca.json'
    rows = json.loads(archive.read_text())
    assert len(rows) == 12
    for row in rows:
        case, kind, level = (row[k] for k in ('case', 'kind', 'level'))
        deck = native.deck(case, kind, level)
        assert ('NoTriplesFragments 1, 2' in deck) == (case == 'exclude')
        assert ('DLPNO-CCSD(T1)' in deck) == (level == 't1')
        assert row['center']['version'] == '7.0.0'
        if level == 't0':
            continue
        center = row['center']
        t0 = next(r['center'] for r in rows
                  if r['case'] == case and r['kind'] == kind and r['level'] == 't0')
        restored = np.sum(list(center['spin_terms'].values()), axis=0)
        _assert(restored, [t0['t'], center['t']], 3.e-12)
        _assert(center['energy']-center['t'], t0['energy']-t0['t'], 4.e-12)
        if case != 'exclude':
            assert center['iteration_cut'] == 0.
            controls = row['controls']
            _assert(controls['ccsd']['energy'], center['energy']-center['t'], 3.e-12)
            for name in ('plain', 'coefficients', 'tightcc', 'zero'):
                _assert(controls[name]['t'], center['t'], 3.e-12)


@pytest.mark.parametrize('case,kind,level,driver', [
    ('mixed', 'qro', 't1', 'gpu'), ('full', 'rohf', 't0', 'gpu-scf'),
    ('triplet', 'qro', 't1', 'gpu-scf')])
def test_device_energy_adjoint_and_spin_field(case, kind, level, driver, monkeypatch):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')
    from benchmarks.dlpno_fragment_open import solve
    if driver == 'gpu':
        # Exercise the host transfer of per-chunk TNO ranks, even with
        # only one accelerator available to the regression suite.
        monkeypatch.setenv('DLPNO_MP', '1')
        monkeypatch.setenv('DLPNO_MP_FORCE', '1')
        monkeypatch.setenv('DLPNO_MP_DEVS', '0')
    m, opts = b.problem(case, kind)
    s = solve(m, opts, kind=kind, ccsd=True, triples=level, driver=driver)
    ref = solve(m, opts, kind=kind, ccsd=True, triples=level, driver='cpu')
    if driver == 'gpu-scf':
        assert isinstance(s.mf.mo_coeff, cp.ndarray)
    base = b.fields.solver(s)
    if driver == 'gpu':
        assert base.t0_mp_devs() == [0]
    _assert(s.e['t'], ref.e['t'], 2.e-10)
    for stage, ranks in base.fragment_plan.tno_ranks.items():
        np.testing.assert_equal(ranks, ref.fragment_plan.tno_ranks[stage])
    settings = dict(backend='cupy', ri_backend='gpu', integral_backend='local')
    g = s.nuc_grad_method(**settings)
    expected = ref.nuc_grad_method(integral_backend='local')
    _assert(g.kernel([2]), expected.kernel([2]), 1.e-8)
    assert g.diagnostics['triples_sources']['backend'] == 'cupy'
    if level == 't1':
        assert g.diagnostics['triples']['lambda_solves'] == 1
    key = (1, 0, 0)
    _assert(g.triple_kernel(key, [2]), expected.triple_kernel(key, [2]), 1.e-8)
    d = dlpno_field.kernel(s, triple=key, **settings)
    _assert(d.spin_dm, dlpno_field.kernel(ref, triple=key).spin_dm, 1.e-8)
