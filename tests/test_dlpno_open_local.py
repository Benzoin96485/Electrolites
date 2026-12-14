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

    def compact(mol, auxmol, *args, **kwargs):
        assert auxmol.natm < mf.mol.natm
        return aux_e2(mol, auxmol, *args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail('dense correlation RI derivatives were requested')

    monkeypatch.setattr(df.incore, 'aux_e2', compact)
    monkeypatch.setattr(open_orbitals, 'three_center_derivatives', unexpected)
    method = d.nuc_grad_method()
    g = method.kernel()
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
    with pytest.raises(ValueError, match='local RI replay'):
        d.nuc_grad_method(integral_backend='dense').kernel()
    d.local_ri_options.update(lmo_cut=0., pao_cut=0.)
    with pytest.raises(ValueError, match='supports differ'):
        d.nuc_grad_method().kernel()


@pytest.fixture
def cuda_graph(monkeypatch):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('CUDA device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    monkeypatch.setenv('DLPNO_ADJOINT_CUDA_GRAPH', '1')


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
    assert method.diagnostics['ccsd']['operator']['graph']['released']


def test_local_gpu_screened_tail_difference(cuda_graph):
    data = probe(1, 9., 1e-5, 'cupy', 'gpu', fd=True)
    assert data['far_cell_pairs'] > 0
    assert data['translation_max'] < 1e-9
    assert abs(data['fd_error']) < 2e-8
