"""Open-shell local RI, sparse topology and single-device adjoint checks."""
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
from electrolites.dlpno.open_ccsd_batch import BatchPlan
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.dlpno.setup import PairList


def _baseline():
    path = Path(__file__).parents[1] / 'benchmarks/data/dlpno_open_gradient_validation_20261214.json'
    record, = [r for r in json.loads(path.read_text())['cases']
               if r['reference'] == 'qro' and r['spin'] == 1 and r['truncated']]
    return np.array(record['t1_gradient'])


def test_sparse_replacements_match_unrestricted_spin_scan():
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
    for i, j in pairs:
        expected = []
        for k in occupied:
            if k in (i, j):
                continue
            for other, source in (((i, k), j), ((k, j), i)):
                if other in pairs and d._fock_oo(k, source):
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
    assert method.diagnostics['ccsd']['primal_iterations'] < d.ccsd_iterations
    np.testing.assert_allclose(g, _baseline(), atol=2e-9, rtol=0.)
    assert method.profile['integral_backend'] == 'local'
    assert method.profile['ri']['integral_blocks']['ri_backtransform_atoms'] == 3
    for name, order in [('lmp2', 2), ('triples', 3)]:
        info = method.diagnostics[name]
        assert info['operator']['order'] == order
        assert info['operator']['links'] > 0
        assert info['adjoint_residual'] < 1e-8


def test_local_tail_and_screened_nuclear_difference():
    data = probe(1, 9., 1e-5, 'numpy', 'cpu', fd=True)
    assert data['far_cell_pairs'] > 0
    assert data['envelopes']['total'] < data['nao']*data['atoms']
    assert data['derivative_elements'] > 0
    assert data['translation_max'] < 1e-9
    assert abs(data['fd_error']) < 2e-8
    assert data['pairs'] == 10


def test_replay_requires_parent_coefficient_supports():
    d = driver(dimers=1)
    d.stop_after = 'mp2'
    d.kernel()
    with pytest.raises(ValueError, match='derivative_tile_ao'):
        d.nuc_grad_method(ri_tile_ao=-1).kernel()
    with pytest.raises(ValueError, match='local RI replay'):
        d.nuc_grad_method(integral_backend='dense').kernel()
    d.local_ri_options.update(lmo_cut=0., pao_cut=0.)
    with pytest.raises(ValueError, match='supports differ'):
        d.nuc_grad_method().kernel()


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


def test_batched_pullback_matches_host_with_independent_seeds():
    linear = _spin_linearization()
    plan = BatchPlan(linear)
    assert plan.statistics['gemms'] > 0
    rng = np.random.default_rng(713)
    for _ in range(3):
        seed = rng.normal(size=22)
        np.testing.assert_allclose(plan.apply_numpy(seed), linear([seed])[0],
                                   rtol=1e-12, atol=1e-11)


def test_triplet_replay_and_real_ccsd_batch(monkeypatch):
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
    cold = d.nuc_grad_method(ri_tile_ao=0)
    reference = cold.kernel()
    original = open_adjoint.implicit
    checks = []

    def check(name, x, residual, *args, **kwargs):
        if name == 'ccsd':
            linear = ad.Linearization([residual], [x])
            plan = BatchPlan(linear)
            seed = np.random.default_rng(731).normal(size=x.size)
            np.testing.assert_allclose(plan.apply_numpy(seed), linear([seed])[0],
                                       rtol=0., atol=1e-10)
            checks.append(plan.statistics['gemms'])
        return original(name, x, residual, *args, **kwargs)

    monkeypatch.setenv('DLPNO_OPEN_CCSD_WARM_START', '1')
    monkeypatch.setattr(open_adjoint, 'implicit', check)
    warm = d.nuc_grad_method(ri_tile_ao=3)
    np.testing.assert_allclose(warm.kernel(), reference, atol=2e-9, rtol=0.)
    assert len(checks) == 1 and checks[0] > 0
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


def test_gpu_batched_pullback_changes_seeds(cuda_graph):
    from electrolites.dlpno.open_ccsd_gpu import BatchedTranspose
    linear = _spin_linearization()
    action = BatchedTranspose(linear)
    try:
        rng = np.random.default_rng(418)
        for seed in (rng.normal(size=22), np.zeros(22), rng.normal(size=22)):
            np.testing.assert_allclose(action(seed), linear([seed])[0], rtol=1e-12, atol=1e-11)
    finally:
        action.close()
    assert action.statistics['graph']['released']


def test_gpu_shell_tiles_match_explicit_center_derivatives(cuda_graph):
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
    for atom in (0, 1):
        q = compact_molecule(aux, [atom])
        a = rng.normal(size=(mol.nao, 4))
        b = rng.normal(size=(q.nao, mol.nao, 4))
        gamma = .5*np.einsum('mi,Qni->mnQ', a, b)
        ip1 = df.incore.aux_e2(mol, q, 'int3c2e_ip1', comp=3)
        ip2 = df.incore.aux_e2(mol, q, 'int3c2e_ip2', comp=3)
        centers = -np.einsum('mnQ,xmnQ->mx', gamma+gamma.swapaxes(0, 1), ip1)
        ref = np.array([centers[i:j].sum(0) for _, _, i, j in mol.aoslice_by_atom()])
        ref[atom] -= np.einsum('mnQ,xmnQ->x', gamma, ip2)
        actual = np.zeros_like(ref)
        block._contract_ip1(atom, np.arange(mol.natm), {'lmo': cp.asarray(a)},
                            {'lmo': cp.asarray(b)}, actual)
        np.testing.assert_allclose(actual, ref, rtol=0., atol=2e-9)
    assert block.counts['derivative_tiles'] > 2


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


def test_local_gpu_screened_tail_difference(cuda_graph):
    data = probe(1, 9., 1e-5, 'cupy', 'gpu', fd=True)
    assert data['far_cell_pairs'] > 0
    assert data['translation_max'] < 1e-9
    assert abs(data['fd_error']) < 2e-8
