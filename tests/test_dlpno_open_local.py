"""Open-shell local RI, sparse topology and adjoint checks."""
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pytest
from pyscf import df

from benchmarks.dlpno_open_gradient_check import CUTS, TIGHT
from benchmarks.dlpno_open_local import driver, probe, reference
from electrolites.dlpno import open_orbitals
from electrolites.dlpno import reverse as ad
from electrolites.dlpno.open_ccsd_batch import BatchPlan, partition_rows, row_shards
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.dlpno.setup import PairList


def _baseline():
    path = Path(__file__).parents[1] / 'benchmarks/data/dlpno_open_gradient_validation_20261214.json'
    record, = [r for r in json.loads(path.read_text())['cases']
               if r['reference'] == 'qro' and r['spin'] == 1 and r['truncated']]
    return np.array(record['t1_gradient'])


def test_open_capacity_geometries():
    from benchmarks.dlpno_open_capacity import molecule
    for case, natm, charge, spin in [('c20', 61, 0, 1), ('mn6n', 25, 2, 5), ('cu6', 19, 2, 1)]:
        mol = molecule(case)
        assert (mol.natm, mol.charge, mol.spin) == (natm, charge, spin)
        xyz = mol.atom_coords(unit='Angstrom')
        d = np.linalg.norm(xyz[:, None]-xyz, axis=2)
        assert d[np.triu_indices(natm, 1)].min() > .9
        if charge:
            assert np.count_nonzero((mol.atom_charges() > 1) & (d[0] > 0) & (d[0] < 2.5)) == 6
        else:
            np.testing.assert_allclose(np.diag(d[:20, :20], k=1), 1.53)
            assert np.count_nonzero(d[0, 20:] < 1.2) == 2
            assert np.count_nonzero(d[19, 20:] < 1.2) == 3


def test_displaced_energy_detects_same_rank_pao_column_changes():
    from types import SimpleNamespace
    from benchmarks.dlpno_open_local import _solve_with_pivots
    from electrolites.dlpno.setup import orthogonalization_trace, pivoted_cholesky

    def solve(order):
        metric = np.diag(np.array([1., 1., 1.e-10])[order])
        d = SimpleNamespace(kernel=lambda: pivoted_cholesky(metric, 1.e-8))
        _solve_with_pivots(d)
        return d._benchmark_pivots

    def fail():
        raise RuntimeError('Failed energy solve')

    outer = []
    token = orthogonalization_trace.set(outer)
    try:
        center = solve([0, 1, 2])
        assert center == solve([1, 0, 2])
        assert center != solve([0, 2, 1])
        assert outer == [[3, [0, 1], 2], [3, [0, 1], 2], [3, [0, 2], 2]]
        with pytest.raises(RuntimeError, match='Failed energy solve'):
            _solve_with_pivots(SimpleNamespace(kernel=fail))
        assert orthogonalization_trace.get() is outer
    finally:
        orthogonalization_trace.reset(token)


def test_c12_saved_gradients_against_independent_energies():
    """Recompute the C12 comparisons without repeating the Slurm calculations."""
    from benchmarks.dlpno_open_alkyl import check_derivative
    from benchmarks.dlpno_open_capacity import molecule
    from benchmarks.dlpno_open_spatial import displacement

    path = Path(__file__).parents[1] / 'benchmarks/data/dlpno_open_c12_validation_20261215.json'
    record = json.loads(path.read_text())
    mol = molecule('c12')
    np.testing.assert_allclose(mol.atom_coords(), record['system']['geometry_bohr'], atol=1e-12, rtol=0)
    fd, runs = record['finite_difference'], record['runs']
    assert set(runs) == {f'{v}-g{n}' for v in ('baseline', 'candidate') for n in (1, 2)}
    assert len({run['parent_sha256'] for run in runs.values()}) == 1
    assert all(run['max_solver_residual'] < 1e-8 for run in runs.values())
    gradients = {k: np.asarray(r['gradient']) for k, r in runs.items()}
    for g in gradients.values():
        assert g.shape == (mol.natm, 3) and np.isfinite(g).all()
        assert np.max(abs(g.sum(axis=0))) < 1e-8
    for left, right in combinations(gradients.values(), 2):
        np.testing.assert_allclose(left, right, rtol=0, atol=2e-9)

    center = fd['undisplaced_mp2']
    assert center['metric_domains'] == 752
    assert center['mp2_center_error'] == 0.
    tol = fd['tolerance_Eh_per_bohr']
    assert tol == 2e-8
    assert [d['seed'] for d in fd['directions']] == [472, None]
    for series in fd['directions']:
        seed = series['seed']
        direction = displacement(mol.natm, seed=seed)
        np.testing.assert_allclose(direction, series['direction'], atol=1e-14, rtol=0)
        # Use only displaced energies for the two independent reference stencils.
        hf = series['reference_only']['displacements']
        assert all(x['scf_stable'] and min(x['occupied_singular_values']) > .999 for x in hf)
        e = {x['delta']: x['energy'] for x in hf}
        ref = [(e[h]-e[-h])/(2*h) for h in (2e-3, 1e-3, 5e-4)]
        extrapolated = np.array([(4*b-a)/3 for a, b in zip(ref, ref[1:])])
        ref_analytic = np.vdot(fd['rohf_center']['gradient'], direction)
        np.testing.assert_allclose(extrapolated, ref_analytic, atol=tol, rtol=0)
        steps = [1e-4, 5e-5] if seed is None else [1e-4, 5e-5, 2.5e-5, 1.25e-5, 6.25e-6]
        assert [c['step_bohr'] for c in series['checks']] == steps
        for check in series['checks']:
            h, p, m = check['step_bohr'], check['plus'], check['minus']
            assert (p['delta'], m['delta']) == (h, -h)
            for side in (p, m):
                assert side['seed'] == seed and side['scf_stable'] and side['scf_norm'] < 1e-10
                assert side['min_lmo_overlap'] > .999 and side['pair_match'] and side['strong_match']
                assert all(side[k] == center[k] for k in ('mp2_digest', 'crude_digest', 'pair_domain_digest'))
                stable = (all(side['signature']) and side['tno_passes'] == [True]*3
                          and side['pivot_stages'] == center['pivot_stages']
                          and side['support_signatures'] == center['support_signatures'])
                assert stable == side['branches_match']
            stable = p['branches_match'] and m['branches_match']
            assert check['branches_match'] == stable
            if seed == 472 and h >= 1.25e-5:
                assert not stable and not check['accepted'] and not check['split_accepted']
                assert bool(p['pivot_changes']) == (h >= 2.5e-5)
                assert all(r['center_rank'] == r['rank'] for r in p['pivot_changes'])
                assert m['tno_passes'] == [True, True, False]
                assert m['mismatch_2'][0][1:] == [[29, 32, 32], 11, [29, 32, 32], 10]
                continue
            assert stable and check['split_accepted']
            plus, minus = p['energy'], m['energy']
            raw = (plus['tot']-minus['tot'])/(2*h)
            corr = (plus['corr']-minus['corr'])/(2*h)
            assert raw == check['central_difference']
            np.testing.assert_allclose(extrapolated+corr, check['split_difference'], atol=1e-15, rtol=0)
            raw_ok = True
            for tag, g in gradients.items():
                projected = np.vdot(g, direction)
                np.testing.assert_allclose(extrapolated+corr, projected, atol=tol, rtol=0)
                assert abs(projected-ref_analytic-corr) <= tol
                assert abs(projected-raw-check['projections'][tag]['error']) < 1e-14
                raw_ok &= bool(abs(projected-raw) <= tol)
                if check['accepted']:
                    check_derivative(g, direction, plus['tot'], minus['tot'], h)
            assert check['accepted'] == raw_ok
    assert fd['directions'][1]['checks'][0]['accepted']


def test_half_fit_factor_and_rhs_pullback():
    from electrolites.dlpno.open_adjoint import _cholesky, _half_solve
    rng = np.random.default_rng(597)
    a = rng.normal(size=(11, 11))
    metric = ad.Variable(a @ a.T+np.eye(len(a)))
    rhs = ad.Variable(rng.normal(size=(11, 30)))
    factor = _cholesky(metric)
    value = _half_solve(factor, rhs, lower=True)
    reference = ad.solve(factor, rhs)
    np.testing.assert_allclose(value.v, reference.v, rtol=0., atol=1.e-13)
    seed = rng.normal(size=value.shape)
    for leaves in ([metric, rhs], [metric], [rhs]):
        for actual, expected in zip(ad.Linearization([value], leaves)([seed]),
                                    ad.Linearization([reference], leaves)([seed])):
            np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-12)


def test_large_slice_and_repeated_scatter():
    rng = np.random.default_rng(550)
    for key in (np.s_[1:5, ::-1], np.s_[np.int64(1), :], np.s_[..., 1::2],
                np.s_[None, :, :], np.s_[[2, 2, 5], :], np.s_[[1, -5], :]):
        target = rng.normal(size=(6, 512))
        values = rng.normal(size=target[key].shape)
        expected = target.copy()
        np.add.at(expected, key, values)
        ad.IndexedCotangent(target.shape, key, values).add_to(target)
        np.testing.assert_array_equal(target, expected)


def test_coupled_singles_step():
    from electrolites.dlpno.open_singles import _groups, coupled_singles, singles_transpose
    rng = np.random.default_rng(472)
    original = driver()
    original.kernel()
    d = driver()
    d.coupled_singles = True
    d.kernel()
    for key in ('ccsd', 't', 'tot'):
        assert abs(d.e[key]-original.e[key]) < 2e-10
    np.testing.assert_allclose(d.nuc_grad_method().kernel(), original.nuc_grad_method().kernel(),
                               rtol=0., atol=2e-9)

    # A directional difference of the actual dressed Fock term should
    # return the input after applying the unpartitioned preconditioner.
    (columns, size), = _groups(d, 256)
    assert size > 1
    direction = [np.zeros_like(t) for t in d.T1]
    for i, (_, active, _) in columns.items():
        direction[i][active] = rng.normal(size=direction[i][active].shape)

    def fock(h):
        d.T1 = [h*t for t in direction]
        result = []
        for i, (x, _) in enumerate(d.so):
            p = d.pl.ij[x, x]
            result.append(d._dress(p)['Ft'][d.cc[p]['o']:, d.cc[p]['pos'][i]])
        return result

    h = 1.e-5
    residual = [(p-m)/(2*h) for p, m in zip(fock(h), fock(-h))]
    steps = coupled_singles(d)(residual)
    for i in columns:
        np.testing.assert_allclose(steps[i], direction[i], atol=2.e-8, rtol=1.e-8)
    assert coupled_singles(d, limit=0)(residual) == {}
    blocks = list(_groups(d, max(a.stop-a.start for _, a, _ in columns.values())))
    assert len(blocks) > 1
    assert sum(n for _, n in blocks) == size

    # The adjoint packs all alpha singles first, then all beta singles.
    # Check both packing and transpose on a nonsymmetric local Jacobian.
    singles = [columns[i][1] for i in range(len(d.so))]
    seed = rng.normal(size=size+3)
    diagonal = rng.uniform(.5, 2., len(seed))
    result = singles_transpose(d, singles)(seed, diagonal)
    rhs = np.concatenate([r[a] for r, a in zip(residual, singles)])
    delta = np.concatenate([steps[i][a] for i, a in enumerate(singles)])
    np.testing.assert_allclose(result[:size] @ rhs, seed[:size] @ delta, atol=2.e-11)
    np.testing.assert_allclose(result[size:], seed[size:]/diagonal[size:])

    # Exercise the soft-mode guard independently of the raw singular values.
    d.singles_floor = 10.
    damped = coupled_singles(d)(residual)
    delta = np.concatenate([damped[i][a] for i, a in enumerate(singles)])
    result = singles_transpose(d, singles)(seed, diagonal)
    assert np.linalg.norm(delta) <= (1.+1.e-12)*np.linalg.norm(rhs)/d.singles_floor
    np.testing.assert_allclose(result[:size] @ rhs, seed[:size] @ delta, atol=2.e-11)


def test_batched_parent_and_weak_dressing_match_scalar(monkeypatch):
    from benchmarks.dlpno_open_triples import model
    outputs = []
    for setting in ('0', '1'):
        for flag in ('PRIMAL_BLOCKS', 'COMPACT_RING', 'WEAK_DRESS'):
            monkeypatch.setenv('DLPNO_OPEN_'+flag, setting)
        d, _ = model('ch3')
        assert any(x != y and not d.strong[p] for p, (x, y) in enumerate(d.pl.pairs))
        grad = d.nuc_grad_method()
        g = grad.kernel()
        outputs.append((d, g))
        if setting == '1':
            assert d.diagnostics['ccsd_sources']['omitted_occupied_columns'] > 0
            assert grad.diagnostics['ccsd_sources']['omitted_occupied_columns'] > 0
    (old, ref), (new, g) = outputs
    assert abs(old.e['tot']-new.e['tot']) < 1.e-11
    for key in old.T2:
        np.testing.assert_allclose(old.T2[key], new.T2[key], atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(ref, g, atol=2.e-9, rtol=0.)


@pytest.mark.parametrize('projected', [False, True])
def test_sparse_replacements_match_unrestricted_spin_scan(projected):
    # Two overlapping triangles. A replacement can be absent from the
    # neighborhood of the orbital that leaves the pair or triple.
    d = object.__new__(CPUUDLPNO)
    d.n, d.nda = 4, 3
    d.so = [(i, 0) for i in range(d.n)] + [(i, 1) for i in range(d.nda)]
    d.so_index = {k: i for i, k in enumerate(d.so)}
    mask = np.ones((d.n, d.n), dtype=bool)
    mask[0, 3] = mask[3, 0] = False
    d.pl = PairList(d.n, mask, sparse=True)
    d.lmos = [d.pl.lmos(p) for p in range(len(d.pl))]
    d.Fa_lmo = np.add.outer(np.arange(d.n), np.arange(d.n))+1.
    d.Fb_lmo = -d.Fa_lmo
    d.opt = dict(F_CUT=1e-8, F_CUT_T=1e-8)
    d._so_pairs()
    occupied = range(len(d.so))
    pairs = [(i, j) for i, j in permutations(occupied, 2) if mask[d.so[i][0], d.so[j][0]]]
    assert d.sop == pairs
    if projected:
        # HFLD projects inter- and intra-subsystem pairs separately.
        d.lmp2_mask = np.array([(x < 2) != (y < 2) for x, y in d.pl.pairs])
    for i, j in pairs:
        expected = []
        for k in occupied:
            if k in (i, j):
                continue
            for other, source in (((i, k), j), ((k, j), i)):
                if (other in pairs and d._fock_oo(k, source) and
                        (not projected or d.lmp2_mask[d._sp((i, j))] == d.lmp2_mask[d._sp(other)])):
                    expected.append((other, d._sp(other), d._fock_oo(k, source)))
        assert list(d._mp2_links(i, j)) == expected
    triples = {t for t in combinations(occupied, 3)
               if all(p in pairs for p in combinations(t, 2))}
    for key in triples:
        expected = []
        for k in occupied:
            if k in key:
                continue
            for source in key:
                order = [k if i == source else i for i in key]
                other = tuple(sorted(order))
                if other in triples and d._fock_oo(k, source):
                    sign = np.linalg.det(np.eye(3)[np.argsort(order)])
                    expected.append((other, sign*d._fock_oo(k, source)))
        assert list(d._triples_links(key, triples)) == expected


def test_local_exact_limit_and_no_global_correlation_ri(monkeypatch):
    mf = reference(0, 9.)
    d = CPUUDLPNO(mf, reference='qro', triples='t1', integral_backend='local',
                   verbose=0, **TIGHT, **CUTS)
    aux_e2 = df.incore.aux_e2
    calls = []

    def compact(mol, auxmol, *args, **kwargs):
        assert auxmol.natm < mf.mol.natm
        if kwargs.get('comp') == 3:
            calls.append(kwargs['intor'])
            assert 'shls_slice' in kwargs
        return aux_e2(mol, auxmol, *args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail('dense correlation RI derivatives were requested')

    monkeypatch.setattr(df.incore, 'aux_e2', compact)
    monkeypatch.setattr(open_orbitals, 'three_center_derivatives', unexpected)
    monkeypatch.setenv('DLPNO_OPEN_CCSD_WARM_START', '1')
    method = d.nuc_grad_method(ri_tile_ao=4)
    g = method.kernel()
    assert set(calls) == {'int3c2e_ip1'}
    assert method.diagnostics['ccsd']['initial_guess']['doubles'] > 0
    assert method.diagnostics['ccsd']['reused_root']
    assert method.diagnostics['ccsd']['primal_iterations'] == 0
    assert method.diagnostics['ccsd']['root_check']['rms'] < TIGHT['R_CONVERGENCE']
    assert method.diagnostics['triplet_ri']['hits'] > 0
    sources = method.diagnostics['triples_sources']
    assert not sources['shared_t0']  # truncated TNO ranks need the third pass
    assert sources['reverse_tiles'] > 0 and sources['scalar_spin_triples'] == 0
    assert not method.diagnostics['triples']['forward']['fallback']
    np.testing.assert_allclose(g, _baseline(), atol=2e-9, rtol=0.)
    assert method.profile['integral_backend'] == 'local'
    assert method.profile['ri']['integral_blocks']['ri_backtransform_atoms'] == 3
    for name, order in [('lmp2', 2), ('triples', 3)]:
        info = method.diagnostics[name]
        assert info['operator']['order'] == order
        assert info['operator']['links'] > 0
        assert info['adjoint_residual'] < 1e-8


def test_oversized_triples_source_falls_back(monkeypatch):
    from electrolites.dlpno import open_triples_sources
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB', '1024')
    original = open_triples_sources.triples_sources
    monkeypatch.setattr(open_triples_sources, 'triples_sources',
                        lambda state, save: original(state, save, limit=1))
    d = driver()
    d.kernel()
    method = d.nuc_grad_method()
    np.testing.assert_allclose(method.kernel(), _baseline(), atol=2e-9, rtol=0.)
    stats = method.diagnostics['triples_sources']
    assert stats['scalar_spin_triples'] > 0 and stats['tiles'] == 0
    assert stats['workspace_limit_bytes'] == 1 < stats['largest_domain_bytes']


def test_configurable_triples_workspace(monkeypatch):
    d = driver()
    d.kernel()
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB', '1024')
    method = d.nuc_grad_method()
    np.testing.assert_allclose(method.kernel(), _baseline(), atol=2e-9, rtol=0.)
    stats = method.diagnostics['triples_sources']
    assert stats['workspace_limit_bytes'] == (1024 << 20)
    assert 0 < stats['largest_domain_bytes'] <= stats['estimated_peak_tile_bytes']
    assert stats['estimated_peak_tile_bytes'] <= stats['workspace_limit_bytes']
    assert stats['scalar_spin_triples'] == 0
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB', '0')
    with pytest.raises(ValueError, match='workspace must be positive'):
        d.nuc_grad_method().kernel()


def test_local_tail_and_screened_nuclear_difference():
    data = probe(1, 9., 1e-5, 'numpy', 'cpu', fd=True, somo_hops=2)
    assert data['somo']['kept'] < data['somo']['full']
    assert data['far_cell_pairs'] > 0
    assert data['envelopes']['total'] < data['nao']*data['atoms']
    assert data['derivative_elements'] > 0
    assert data['translation_max'] < 1e-9
    assert abs(data['fd_error']) < 2e-8
    assert data['pairs'] == 10


def test_verified_boys_adjoint_matches_spectral(monkeypatch):
    from benchmarks.dlpno_open_spatial import energy
    d = energy(0, 10., 2, 1e-4)
    assert d.localization_info['domo']['scaled_curvature'] > 1e-8
    gr = d.nuc_grad_method()
    actual = gr.kernel()
    assert gr.diagnostics['boys_domo']['solver'] == 'minres'
    assert gr.diagnostics['boys_domo']['adjoint_residual'] < 1e-8
    monkeypatch.setattr(d, 'localization_info', {})
    dense = d.nuc_grad_method()
    np.testing.assert_allclose(dense.kernel(), actual, atol=2e-10, rtol=0.)
    assert dense.diagnostics['boys_domo']['solver'] == 'spectral'


def test_mixed_somo_overlap_by_label():
    from types import SimpleNamespace
    rng = np.random.default_rng(410)
    d = object.__new__(CPUUDLPNO)
    d._S = {}
    d.orb = SimpleNamespace(S_pao=np.eye(3))
    d.pao = [np.array([0, 1]), np.array([1, 2])]
    d.somo_domains = [np.array([4, 5]), np.array([5, 6])]
    d.Xa = [rng.normal(size=(2, n)) for n in (1, 2)]
    d.Xb = [rng.normal(size=(4, n)) for n in (3, 4)]
    # Only PAO 1 and SOMO 5 occur on both sides of this rectangular link.
    left, right = d.Xb
    ref = left[[1, 3]].T @ right[[0, 2]]
    np.testing.assert_allclose(d.S(0, 1)[1:, 2:], ref, atol=1e-14)
    np.testing.assert_allclose(d.S(1, 0), d.S(0, 1).T, atol=1e-14)


def _check_ccsd_sources(device, limit):
    from electrolites.dlpno.open_ccsd_sources import products
    rng = np.random.default_rng(90210)
    inputs = [ad.Variable(rng.normal(size=s)) for s in ((53, 7), (53, 37), (9, 2))]
    pairs = [(0, 1), (1, 1), (1, 0), (2, 2)]
    stats = dict(tiles=0, products=0, reverse_products=0, largest_tile_bytes=0)
    requests = [(k, inputs[i], inputs[j]) for k, (i, j) in enumerate(pairs)]
    actual = products(requests, device, stats, limit=limit)
    expected = [x.T @ y for _, x, y in requests]
    for k, ref in enumerate(expected):
        np.testing.assert_allclose(actual[k].v, ref.v, atol=2e-12, rtol=1e-13)
    reverse = ad.Linearization(list(actual.values()), inputs)
    reference = ad.Linearization(expected, inputs)
    for _ in range(2):
        seeds = [rng.normal(size=x.shape) for x in expected]
        for x, y in zip(reverse(seeds), reference(seeds)):
            np.testing.assert_allclose(x, y, atol=2e-12, rtol=1e-13)
    assert stats['tiles'] == (1 if limit > 1 else len(pairs))
    assert stats['products'] == len(pairs)
    assert stats['reverse_products'] == 4*len(pairs)


@pytest.mark.parametrize('limit', [1, 64 << 20])
def test_ccsd_source_tiles(limit):
    _check_ccsd_sources(False, limit)


def test_gpu_ccsd_source_tiles(cuda_graph):
    _check_ccsd_sources(True, 64 << 20)


def test_replay_requires_parent_coefficient_supports():
    d = driver(dimers=1)
    d.stop_after = 'mp2'
    d.kernel()
    with pytest.raises(ValueError, match='derivative_tile_ao'):
        d.nuc_grad_method(ri_tile_ao=-1).kernel()
    with pytest.raises(ValueError, match='local RI replay'):
        d.nuc_grad_method(integral_backend='dense').kernel()
    d.local_ri_options.update(ri_pair_cut=1e-4)
    with pytest.raises(ValueError, match='AO pair supports differ'):
        d.nuc_grad_method().kernel()
    d.local_ri_options.update(ri_pair_cut=0.)
    d.local_ri_options.update(lmo_cut=0., pao_cut=0.)
    with pytest.raises(ValueError, match='supports differ'):
        d.nuc_grad_method().kernel()
    for hops in (0, -1, True, 1.2):
        with pytest.raises(ValueError, match='somo_hops'):
            CPUUDLPNO(d.mf, integral_backend='local', somo_hops=hops)
    with pytest.raises(ValueError, match='somo_hops'):
        CPUUDLPNO(d.mf, somo_hops=1)


@pytest.mark.parametrize('reuse', [False, True])
def test_bad_cc_root_is_refined(monkeypatch, reuse):
    from electrolites.dlpno import open_ccsd_sources
    d = driver()
    d.kernel()
    # Simulate a stale parent root whose dimensions and gauges still match.
    d.T1[0][0] += 1.e-5
    before = d.T1[0].copy()
    monkeypatch.setenv('DLPNO_OPEN_CCSD_SHARE', '1')
    monkeypatch.setenv('DLPNO_OPEN_REUSE_CCSD_SOURCES', str(int(reuse)))
    builds = []
    original = open_ccsd_sources.prepare

    def count(*args, **kwargs):
        builds.append(kwargs.get('numeric', False))
        return original(*args, **kwargs)

    monkeypatch.setattr(open_ccsd_sources, 'prepare', count)
    method = d.nuc_grad_method()
    np.testing.assert_allclose(method.kernel(), _baseline(), rtol=0., atol=2e-9)
    report = method.diagnostics['ccsd']
    assert report['root_check']['rms'] > TIGHT['R_CONVERGENCE']
    assert not report['reused_root'] and report['primal_iterations'] > 0
    assert report['reused_sources'] is reuse
    assert builds == ([False] if reuse else [False, True])
    assert report['primal_residual'] < 1e-8
    np.testing.assert_array_equal(before, d.T1[0])


def test_forward_and_transpose_with_rectangular_overlaps():
    from types import SimpleNamespace
    from electrolites.dlpno.open_transpose import OverlapTranspose
    rng = np.random.default_rng(742)
    masks = {0: rng.random((2,)*3) < .6, 1: rng.random((3,)*3) < .6}
    overlap = rng.normal(size=(2, 3))
    # Exercise one-way coupling. Even a sign or orientation mistake on
    # a rectangular link must be visible independently of a root solve.
    state = SimpleNamespace(tp=[0, 1], _sot_trip={0: 0, 1: 1},
                            _triples_links=lambda k, _: [(1, -.3)] if k == 0 else [],
                            S=lambda p, q: overlap)
    diagonal = rng.random(sum(m.sum() for m in masks.values()))
    plan = OverlapTranspose(state, masks, diagonal, order=3)
    x, y = rng.normal(size=(2, len(diagonal)))
    t = np.zeros(masks[1].shape)
    k = masks[0].sum()
    t[masks[1]] = x[k:]
    expected = diagonal*x
    expected[:k] += .3*np.einsum('aA,bB,cC,ABC->abc', overlap, overlap, overlap, t)[masks[0]]
    np.testing.assert_allclose(plan.build(np, forward=True)(x), expected, atol=1e-13)
    np.testing.assert_allclose(x @ plan.build(np)(y), expected @ y, atol=1e-13)


def test_ao_product_screen_matches_explicit_mask():
    from pyscf import gto
    from electrolites.dlpno.local_integrals import LocalRIBlocks, ao_pair_neighbors
    mol = gto.M(atom='O 0 0 0; H 0 0 1; H 0 0 6', basis='sto-3g', verbose=0)
    aux = df.addons.make_auxmol(mol, df.make_auxbasis(mol, mp2fit=True))
    block = object.__new__(LocalRIBlocks)
    block.counts = {'integral_calls': 0}
    assert ao_pair_neighbors(mol, 0.) is None
    with pytest.raises(ValueError, match='ri_pair_cut'):
        ao_pair_neighbors(mol, 1.)
    block.ao_neighbors = ao_pair_neighbors(mol, 1e-3)
    pairs = block._pair_mask(np.arange(mol.natm))
    assert np.array_equal(pairs, pairs.T) and not pairs[0, 2]
    owner = np.repeat(mol._bas[:, gto.ATOM_OF], np.diff(mol.ao_loc_nr()))
    mask = pairs[owner[:, None], owner]
    for intor, comp in [('int3c2e', 1), ('int3c2e_ip1', 3), ('int3c2e_ip2', 3)]:
        expected = df.incore.aux_e2(mol, aux, intor=intor, comp=comp)*mask[..., None]
        actual = block._evaluate_raw(mol, aux, intor, comp, pairs)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-12)


def test_parent_triples_reuses_links_only_during_solve(monkeypatch):
    d = driver()
    monkeypatch.setenv('DLPNO_OPEN_PARENT_T_LINKS', '0')
    d.kernel()
    reference = d.T3.copy()
    energy = d.e_ijk.copy()
    start = {k: d.W3[k]/d.D3[k] for k in reference}
    assert any(np.max(abs(start[k]-v)) > 1e-10 for k, v in reference.items())
    original = d._triples_links
    visits = []

    def observed(key, keyset):
        visits.append(key)
        return original(key, keyset)

    monkeypatch.setattr(d, '_triples_links', observed)
    monkeypatch.setenv('DLPNO_OPEN_PARENT_T_LINKS', '1')
    d.T3 = start.copy()
    with monkeypatch.context() as m:
        m.setitem(d.opt, 'MAXITER', 1)
        with pytest.raises(RuntimeError, match='did not converge'):
            d.lccsd_t_iterations()
    assert not hasattr(d, '_parent_t_links')
    visits.clear()
    d.T3 = start.copy()
    e = d.lccsd_t_iterations()
    assert not hasattr(d, '_parent_t_links')
    assert len(visits) == len(reference) == len(set(visits))
    assert abs(e-d.e['t_iter']) < 1e-13
    np.testing.assert_allclose(d.e_ijk, energy, atol=1e-13, rtol=0.)
    for key, value in reference.items():
        np.testing.assert_allclose(d.T3[key], value, atol=1e-12, rtol=0.)


def _spin_linearization():
    """Exercise a projected pair, DF ladder, repeated gathers and scalar weights."""
    rng = np.random.default_rng(335)
    x = ad.Variable(rng.normal(size=22))
    t = x[:16].reshape(4, 4)
    y = x[16:]
    s = rng.normal(size=(6, 4))
    b = rng.normal(size=(9, 4, 4))
    z = ad.Numpy().zeros((4, 4))
    z[1:3, :] = t[[0, 0]]
    z[2, :] = t[1]
    w = ad.einsum('Qac,cd,Qbd->ab', b, t, b)
    r = w + z - t.T*(y @ y)
    v = s @ (r @ (s.T @ y)) - t.sum()*y
    return ad.Linearization([ad.concatenate([r.ravel(), v])], [x])


@pytest.mark.parametrize('window', [2**32, 37])
def test_batched_pullback_matches_host_with_independent_seeds(monkeypatch, window):
    monkeypatch.setattr(BatchPlan, 'WINDOW', window)
    linear = _spin_linearization()
    plan = BatchPlan(linear)
    assert (plan.statistics['workspace_windows'] > 1) == (window == 37)
    assert all(src.max() < window and dst.max() < window
               for src, dst, _ in plan.scatters.values())
    estimate = BatchPlan(linear, estimate=True)
    assert estimate.statistics == plan.statistics
    assert not estimate.products and not estimate.scatters and not estimate.constants
    assert plan.statistics['device_bytes'] == (
        8*plan.size+plan.constants.nbytes+sum(a.nbytes for s in plan.scatters.values() for a in s)
        +56*sum(len(group) for i in range(plan.depth) for _, _, group in plan.product_groups(i)))
    assert plan.statistics['gemms'] > 0
    parts = [(ix, BatchPlan(view)) for ix, view in row_shards(linear, [1, 0])]
    rng = np.random.default_rng(713)
    for _ in range(3):
        seed = rng.normal(size=22)
        np.testing.assert_allclose(plan.apply_numpy(seed), linear([seed])[0],
                                   rtol=1e-12, atol=1e-11)
        np.testing.assert_allclose(sum(p.apply_numpy(seed[ix]) for ix, p in parts),
                                   linear([seed])[0], rtol=1e-12, atol=1e-11)


def test_batch_implicit_unit_weights(monkeypatch):
    linear = _spin_linearization()
    monkeypatch.setenv('DLPNO_OPEN_CCSD_UNIT_SCATTER', '0')
    plain = BatchPlan(linear)
    monkeypatch.setenv('DLPNO_OPEN_CCSD_UNIT_SCATTER', '1')
    compact = BatchPlan(linear)
    assert compact.statistics == BatchPlan(linear, estimate=True).statistics
    count = compact.statistics['unit_scatter_elements']
    assert 0 < count < compact.statistics['scatter_elements']
    assert plain.statistics['device_bytes'] - compact.statistics['device_bytes'] == 8*count
    for key, (src, dst, weights) in compact.scatters.items():
        assert src.size == dst.size == sum(compact.unit_counts[key])+weights.size
    seed = np.random.default_rng(941).normal(size=22)
    np.testing.assert_allclose(compact.apply_numpy(seed), plain.apply_numpy(seed),
                               rtol=1e-12, atol=1e-11)


def test_batch_addresses_above_signed_range():
    from electrolites.dlpno.open_ccsd_batch import _Bar
    plan = BatchPlan(_spin_linearization())
    plan.size = 2**31-1
    index = plan.alloc((3,))
    bar = _Bar(plan, index, plan.depth+1)
    bar[1] = 0.
    plan.scatter(bar, plan.alloc((3,)))
    src, dst, _ = plan.scatters[bar.ready, 0, 0][0]
    np.testing.assert_array_equal(src.astype(np.uint32), [2**31-1, 2**31+1])
    np.testing.assert_array_equal(dst.astype(np.uint32), [2**31+2, 2**31+4])
    span = 2**32
    plan.size = span-2
    index = plan.alloc((4,))
    bar = _Bar(plan, index, plan.depth+2, np.array([3., 4., 5., 6.]))
    plan.scatter(bar, index[::-1])
    for s, d, expected in ((0, span, [3., 4.]), (span, 0, [5., 6.])):
        src, dst, weights = plan.scatters[bar.ready, s, d][0]
        np.testing.assert_array_equal(src, [0, 1] if s else [span-2, span-1])
        np.testing.assert_array_equal(dst, [1, 0] if d else [span-1, span-2])
        np.testing.assert_array_equal(weights, expected)


@pytest.mark.parametrize('devices', [2, 4])
def test_triplet_replay_and_real_ccsd_batch(monkeypatch, devices):
    from pyscf import gto, scf
    from benchmarks.dlpno_open_gradient_check import GEOMETRY
    from electrolites.dlpno import open_adjoint
    mol = gto.M(atom=GEOMETRY, basis='sto-3g', spin=2, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    d = CPUUDLPNO(mf, triples='t1', reference='rohf', integral_backend='local',
                   verbose=0, **TIGHT)
    d.kernel()
    initial = [t.copy() for t in d.T1]
    monkeypatch.setenv('DLPNO_OPEN_CCSD_WARM_START', '0')
    monkeypatch.setenv('DLPNO_OPEN_GROUP_SPIN', '0')
    monkeypatch.setenv('DLPNO_OPEN_CCSD_SOURCES', '0')
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_BATCH', '0')
    monkeypatch.setenv('DLPNO_OPEN_OVERLAP', '0')
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_LINKS', '0')
    monkeypatch.setenv('DLPNO_OPEN_FUSED_RI', '0')
    cold = d.nuc_grad_method(ri_tile_ao=0)
    reference = cold.kernel()
    original = open_adjoint.implicit
    rows = open_adjoint.OpenAdjoint._cc_rows
    owners = []
    checks = []

    def partition(self, g, singles, doubles, **kwargs):
        self._cc_owners, owners[:] = partition_rows(self, singles, doubles, devices)
        if devices == 4:
            assert set(self._cc_owners.values()) == {1, 2, 3}
            assert owners[:len(singles)] == [0]*len(singles)
        return rows(self, g, singles, doubles, **kwargs)

    def check(name, x, residual, *args, **kwargs):
        if name == 'ccsd':
            linear = ad.Linearization([residual], [x])
            plan = BatchPlan(linear)
            seed = np.random.default_rng(731).normal(size=x.size)
            np.testing.assert_allclose(plan.apply_numpy(seed), linear([seed])[0],
                                       rtol=0., atol=1e-10)
            partials = [BatchPlan(v).apply_numpy(seed[ix]) for ix, v in row_shards(linear, owners)]
            np.testing.assert_allclose(sum(partials), linear([seed])[0], rtol=0., atol=1e-10)
            checks.append(plan.statistics['gemms'])
        return original(name, x, residual, *args, **kwargs)

    monkeypatch.setenv('DLPNO_OPEN_CCSD_WARM_START', '1')
    monkeypatch.setenv('DLPNO_OPEN_GROUP_SPIN', '1')
    monkeypatch.setenv('DLPNO_OPEN_CCSD_SOURCES', '1')
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_BATCH', '1')
    monkeypatch.setenv('DLPNO_OPEN_OVERLAP', '1')
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_LINKS', '1')
    monkeypatch.setenv('DLPNO_OPEN_FUSED_RI', '1')
    monkeypatch.setenv('DLPNO_OPEN_TRIPLES_RECTANGULAR', '1')
    monkeypatch.setenv('DLPNO_OPEN_CCSD_SEPARATE_SINGLES', '1')
    monkeypatch.setattr(open_adjoint, 'implicit', check)
    monkeypatch.setattr(open_adjoint.OpenAdjoint, '_cc_rows', partition)
    warm = d.nuc_grad_method(ri_tile_ao=3)
    np.testing.assert_allclose(warm.kernel(), reference, atol=2e-9, rtol=0.)
    assert len(checks) == 1 and checks[0] > 0
    assert warm.diagnostics['ccsd_sources']['reverse_products'] > 0
    assert warm.diagnostics['ccsd_sources']['external_blocks'] > 0
    assert warm.diagnostics['ccsd_blocks']['ring_terms'] > 0
    assert warm.diagnostics['ccsd_groups']['ladder_pairs'] > 0
    assert warm.diagnostics['fitted_blocks']['hits'] > 0
    sources = warm.diagnostics['triples_sources']
    assert sources['shared_t0']
    assert 'omitted_ri_elements' in sources
    assert sources['reverse_spin_triples'] > 0
    assert warm.diagnostics['ccsd']['initial_guess']['singles'] == len(d.so)
    for before, after in zip(initial, d.T1):
        np.testing.assert_array_equal(before, after)


@pytest.fixture
def cuda_graph(monkeypatch):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('CUDA device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    monkeypatch.setenv('DLPNO_ADJOINT_CUDA_GRAPH', '1')
    monkeypatch.setenv('DLPNO_OPEN_CCSD_BATCH', '1')


@pytest.mark.parametrize('fit', [False, True])
def test_spin_projection_device_reverse(cuda_graph, fit):
    from electrolites.dlpno.open_adjoint import _half_solve
    from electrolites.dlpno.open_fitted import _vv
    from electrolites.dlpno.open_projection import vv_projection
    rng = np.random.default_rng(710)
    inputs = [ad.Variable(rng.normal(size=shape)) for shape in
              ((37, 9, 11), (37, 2, 11), (37, 1, 9), (37, 2, 1),
               (9, 4), (11, 7), (11, 6), (12, 8))]
    factor = None
    ref = _vv(*inputs)
    if fit:
        x = rng.normal(size=(37, 37))
        factor = ad.Variable(np.linalg.cholesky(x @ x.T + np.eye(37)))
        ref = _half_solve(factor, ref.reshape(37, -1), lower=True).reshape(ref.shape)
    stats = dict(gpu_vv=0, host_vv=0)
    out = vv_projection(*inputs, factor, device=True, stats=stats)
    np.testing.assert_allclose(out.v, ref.v, atol=3e-13, rtol=1e-13)
    parents = inputs + ([factor] if fit else [])
    host = ad.Linearization([ref], parents)
    gpu = ad.Linearization([out], parents)
    for _ in range(2):
        seed = rng.normal(size=out.shape)
        for x, y in zip(gpu([seed]), host([seed]), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-12)
    assert stats['gpu_vv'] == 2 and not stats['host_vv']


@pytest.mark.parametrize('window', [2**32, 37])
def test_gpu_batched_pullback_changes_seeds(cuda_graph, monkeypatch, window):
    from electrolites.dlpno.open_ccsd_gpu import BatchedTranspose
    monkeypatch.setattr(BatchPlan, 'WINDOW', window)
    linear = _spin_linearization()
    action = BatchedTranspose(linear)
    try:
        rng = np.random.default_rng(418)
        for seed in (rng.normal(size=22), np.zeros(22), rng.normal(size=22)):
            np.testing.assert_allclose(action(seed), linear([seed])[0], rtol=1e-12, atol=1e-11)
    finally:
        action.close()
    assert action.statistics['graph']['released']


@pytest.mark.parametrize('pipeline', [False, True])
def test_gpu_sharded_pullback_changes_seeds(cuda_graph, monkeypatch, pipeline):
    import cupy as cp
    from electrolites.dlpno.open_ccsd_gpu import ShardedTranspose, ccsd_devices
    monkeypatch.setenv('DLPNO_OPEN_CCSD_DEVICES', '0,0')
    with pytest.raises(ValueError, match='distinct'):
        ccsd_devices()
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip('Two visible CUDA devices required')
    monkeypatch.setenv('DLPNO_OPEN_CCSD_DEVICES', '1,0')
    monkeypatch.setenv('DLPNO_OPEN_CCSD_PIPELINE', str(int(pipeline)))
    current = cp.cuda.Device().id
    linear = _spin_linearization()
    action = ShardedTranspose(linear, ccsd_devices(), [1, 0])
    try:
        assert action.statistics['build']['pipeline'] == pipeline
        rng = np.random.default_rng(419)
        for seed in (rng.normal(size=22), np.zeros(22), rng.normal(size=22)):
            np.testing.assert_allclose(action(seed), linear([seed])[0], rtol=1e-12, atol=1e-11)
            assert cp.cuda.Device().id == current
    finally:
        action.close()
    assert cp.cuda.Device().id == current
    assert all(s['graph']['released'] and s['calls'] == 3 for s in action.statistics['shards'])


def test_gpu_sharded_build_failure_closes_both_devices(cuda_graph, monkeypatch):
    import cupy as cp
    from electrolites.dlpno.open_ccsd_gpu import BatchedTranspose, ShardedTranspose
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip('Two visible CUDA devices required')
    current = cp.cuda.Device().id
    monkeypatch.setenv('DLPNO_OPEN_CCSD_PIPELINE', '1')
    original = BatchedTranspose._install
    actions = []

    def install(self, plan):
        actions.append(self)
        original(self, plan)
        if len(actions) == 2:
            raise RuntimeError('failed second upload')

    monkeypatch.setattr(BatchedTranspose, '_install', install)
    with pytest.raises(RuntimeError, match='failed second upload'):
        ShardedTranspose(_spin_linearization(), (1, 0), [1, 0])
    assert cp.cuda.Device().id == current
    assert len(actions) == 2
    assert all(a.statistics['graph']['released'] and a.work is None and not a.steps for a in actions)


@pytest.mark.parametrize('screen', [False, True])
def test_gpu_shell_tiles_match_explicit_center_derivatives(cuda_graph, screen):
    from types import SimpleNamespace
    from pyscf import gto
    import cupy as cp
    from electrolites.dlpno.gpu_integrals import GPULocalRIBlocks
    from electrolites.dlpno.local_integrals import compact_molecule
    mol = gto.M(atom='C 0 0 0; H .14 .97 .36; H -.09 -.85 .63', basis='6-31g*', verbose=0)
    aux = df.addons.make_auxmol(mol, df.make_auxbasis(mol, mp2fit=True))
    rng = np.random.default_rng(31)
    block = object.__new__(GPULocalRIBlocks)
    block.base = SimpleNamespace(mol=mol, auxmol=aux)
    block.counts = dict(integral_calls=0, largest_integral_bytes=0,
                        gpu_integral_calls=0, gpu_largest_integral_bytes=0)
    block.derivative_tile_ao = 4
    if screen:
        # Deliberately omit non-negligible pairs to detect masking errors,
        # including permutations of sorted Cartesian shells.
        block.ao_neighbors = ((0, 2), (1,), (0, 2))
    pairs = block._pair_mask(np.arange(mol.natm))
    owner = np.repeat(mol._bas[:, gto.ATOM_OF], np.diff(mol.ao_loc_nr()))
    for atom in (0, 1):
        q = compact_molecule(aux, [atom])
        a = rng.normal(size=(mol.nao, 4))
        b = rng.normal(size=(q.nao, mol.nao, 4))
        gamma = .5*np.einsum('mi,Qni->mnQ', a, b)
        ip1 = df.incore.aux_e2(mol, q, 'int3c2e_ip1', comp=3)
        ip2 = df.incore.aux_e2(mol, q, 'int3c2e_ip2', comp=3)
        if screen:
            mask = pairs[owner[:, None], owner, None]
            ip1 *= mask
            ip2 *= mask
            value = df.incore.aux_e2(mol, q)*mask
            for name, comp, target in [('int3c2e', 1, value), ('int3c2e_ip1', 3, ip1),
                                       ('int3c2e_ip2', 3, ip2)]:
                actual = block._evaluate_raw(mol, q, name, comp, pairs)
                np.testing.assert_allclose(actual, target, rtol=0., atol=2e-11)
        centers = -np.einsum('mnQ,xmnQ->mx', gamma+gamma.swapaxes(0, 1), ip1)
        ref = np.array([centers[i:j].sum(0) for _, _, i, j in mol.aoslice_by_atom()])
        ref[atom] -= np.einsum('mnQ,xmnQ->x', gamma, ip2)
        actual = np.zeros_like(ref)
        block._contract_ip1(atom, np.arange(mol.natm), {'lmo': cp.asarray(a)},
                            {'lmo': cp.asarray(b)}, actual)
        np.testing.assert_allclose(actual, ref, rtol=0., atol=2e-9)
    assert block.counts['derivative_tiles'] > 2


def test_local_gpu_forced_numerical_refinement(cuda_graph, monkeypatch):
    from electrolites.dlpno import amplitude_initial
    d = driver()
    d.kernel()
    original = amplitude_initial._spin_rotation
    calls = []

    def fail_first(*args):
        calls.append(1)
        return None if len(calls) == 1 else original(*args)

    monkeypatch.setattr(amplitude_initial, '_spin_rotation', fail_first)
    monkeypatch.setenv('DLPNO_OPEN_CCSD_REFINE_GUESS', '1')
    monkeypatch.setenv('DLPNO_OPEN_REUSE_CCSD_SOURCES', '1')
    method = d.nuc_grad_method(backend='cupy', ri_backend='gpu')
    np.testing.assert_allclose(method.kernel(), _baseline(), atol=2e-9, rtol=0.)
    report = method.diagnostics['ccsd']
    assert report['initial_guess']['refinement_guesses'] == 1
    assert report['root_check'] is None and not report['reused_root']
    assert report['primal_iterations'] > 0 and report['reused_sources']
    assert report['primal_residual'] < 1e-8


def test_local_gpu_transposes_and_integrals(cuda_graph):
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    d = DLPNO_CCSD_T(reference(0, 9.), triples='t1', uhf_stability=None,
                     integral_backend='local', ri_backend='gpu', verbose=0, **TIGHT, **CUTS)
    method = d.nuc_grad_method(backend='cupy')
    g = method.kernel()
    np.testing.assert_allclose(g, _baseline(), atol=2e-9, rtol=0.)
    ri = method.profile['ri']['integral_blocks']
    assert ri['gpu_integral_calls'] > 0
    assert ri['gpu_backtransform_atoms'] == 3
    sources = method.diagnostics['ccsd_sources']
    assert sources['backend'] == 'cupy'
    assert sources['reverse_products'] == 2*sources['products'] > 0
    assert method.diagnostics['ccsd']['reused_root']
    assert method.diagnostics['triples_sources']['backend'] == 'cupy'
    assert method.diagnostics['triples_sources']['reverse_tiles'] > 0
    forward = method.diagnostics['triples']['forward']
    assert forward['backend'] == 'cupy' and not forward['fallback']
    assert forward['calls'] > 1 and forward['links'] == method.diagnostics['triples']['operator']['links']
    links = method.diagnostics['triples_links']
    assert links['backend'] == 'cupy'
    assert links['links'] == links['reverse_links'] == forward['links'] > 0
    assert method.diagnostics['ccsd_sources']['external_bytes'] > 0
    assert method.diagnostics['ccsd_blocks']['singles_products'] > 0
    assert method.diagnostics['fitted_blocks']['hits'] > 0
    assert d.solver.local_integrals.statistics()['integral_blocks']['gpu_integral_calls'] > 0
    for name in ('lmp2', 'ccsd', 'triples'):
        info = method.diagnostics[name]
        assert info['operator']['backend'] == 'cupy'
        assert info['operator']['calls'] > 0
        assert info['adjoint_residual'] < 1e-8
    op = method.diagnostics['ccsd']['operator']
    assert op['graph']['released']
    assert op['kind'] == 'batched_ccsd_transpose'
    assert op['kernel_launches'] < op['gemms']
    assert ri['derivative_tiles'] > 0


@pytest.mark.parametrize('gpu_projection', [False, True])
def test_local_gpu_screened_tail_difference(cuda_graph, monkeypatch, gpu_projection):
    monkeypatch.setenv('DLPNO_OPEN_PROJECT_VJP', '1')
    if gpu_projection:
        monkeypatch.setenv('DLPNO_OPEN_PROJECT_GPU_ELEMENTS', '0')
    else:
        monkeypatch.delenv('DLPNO_OPEN_PROJECT_GPU_ELEMENTS', raising=False)
    data = probe(1, 9., 1e-5, 'cupy', 'gpu', fd=True, somo_hops=2)
    fits = data['diagnostics']['fitted_blocks']
    assert fits['gpu_vv' if gpu_projection else 'host_vv'] > 0
    assert fits['host_vv' if gpu_projection else 'gpu_vv'] == 0
    assert data['somo']['kept'] < data['somo']['full']
    assert data['far_cell_pairs'] > 0
    assert data['translation_max'] < 1e-9
    assert abs(data['fd_error']) < 2e-8
