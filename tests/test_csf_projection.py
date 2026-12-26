"""Independent determinant, metric, state and energy checks for sparse CSF-ROPT2."""
import json
from math import comb

import numpy as np
from numpy.testing import assert_allclose
from pyscf.fci import direct_spin1
import pytest

from benchmarks.csf_projection import DATA as LARGE, residual
from benchmarks.csf_ropt2 import DATA, reference
from electrolites import _csf_projection as proj
from electrolites import csf_ropt2 as pt

SMALL = json.loads(DATA.read_text())
ARCHIVE = json.loads(LARGE.read_text())


def interaction(n):
    rng = np.random.default_rng(39)
    h = rng.normal(size=(n, n))
    x = rng.normal(size=(n+1, n, n))
    x += x.transpose(0, 2, 1)
    return h+h.T, np.einsum('Lpq,Lrs->pqrs', x, x)


@pytest.mark.parametrize('nelec', [(0, 0), (1, 0), (0, 2), (1, 3), (2, 2), (3, 2), (4, 4)])
def test_sparse_hamiltonian_rows(nelec, monkeypatch):
    n = 4
    h, g = interaction(n)
    size = comb(n, nelec[0])*comb(n, nelec[1])
    ref = direct_spin1.pspace(h, g, n, nelec, np=size)[1]
    monkeypatch.setattr(proj, '_MAX_LINKS', 53)
    rows = np.random.default_rng(17).permutation(size)
    seen = []
    for row, block in proj._hamiltonian(h, g, n, nelec, rows):
        seen.extend(row)
        assert_allclose(block.toarray(), ref[row], rtol=0, atol=5.e-13)
    assert np.array_equal(rows, seen)


@pytest.mark.parametrize('pattern', ['+++', '++-', '++--', '+-+-', '++-+-'])
@pytest.mark.parametrize('complement', [False, True])
@pytest.mark.parametrize('threshold', [1.e-10, .45])
def test_projector_and_metric(pattern, complement, threshold):
    # A nontrivial threshold checks the *unscaled* metric as well as rank.
    h, g = interaction(len(pattern))
    dense = pt._Active(h, g, pattern)
    sparse = pt._Active(h, g, pattern, 'sparse')
    a = dense._basis(threshold, complement=complement)
    b = sparse._basis(threshold, complement=complement)
    assert a.shape == b.shape
    assert_allclose((b.T @ b).toarray(), np.eye(b.shape[1]), atol=2.e-12, rtol=0)
    assert_allclose(a @ a.T, (b @ b.T).toarray(), atol=2.e-12, rtol=0)
    if complement:
        assert_allclose(b.T @ sparse.ci.ravel(), 0., atol=2.e-12, rtol=0)


@pytest.mark.parametrize('name,internal', [
    ('oh_frozen', 'cisd'), ('ch2t_ri', 'cepa0'), ('ch2s_exact', 'cepa0'),
    ('ch_cisd_ri', 'cisd'), ('co_thr40_cisd', 'cisd'), ('hnos_ri_fc_cisd', 'cisd'),
    ('hnot_thr40', 'cepa0'), ('n2loc_exact', 'cisd'), ('n2loc_ri', 'cepa0'),
    ('n2loc_ri_fc_cisd', 'cisd')])
def test_dense_and_sparse(name, internal):
    mf, ref, kw = reference(SMALL, name)
    a, b = (pt.kernel(mf, ref, internal=internal, projector=mode, batch_size=7, **kw)
            for mode in ('dense', 'sparse'))
    assert a['dimensions'] == b['dimensions']
    assert a['gaps'] == pytest.approx(b['gaps'], rel=0, abs=1.e-9)
    assert a['e_class'] == pytest.approx(b['e_class'], rel=0, abs=1.e-10)
    assert abs(a['e_tot']-b['e_tot']) < 1.e-10
    keys = (('cisd_ci', 'cisd_energies', 'cisd_weights') if internal == 'cisd'
            else ('cepa0_first_order', 'cepa0_denominators'))
    for key in keys:
        assert_allclose(a[key], b[key], atol=1.e-8, rtol=0)


@pytest.mark.parametrize('internal', ['cisd', 'cepa0'])
def test_eight_singly_occupied(internal, monkeypatch):
    mf, ref, kw = reference(ARCHIVE, 'c2loc')
    mf.max_memory = 512
    with pytest.raises(MemoryError):
        pt.kernel(mf, ref, projector='dense', **kw)

    def dense_matrix(*args, **kwargs):
        pytest.fail('attempted a full active-space determinant matrix')

    monkeypatch.setattr(pt._Active, 'matrix', dense_matrix)
    if internal == 'cisd':
        with pytest.warns(RuntimeWarning, match='lowest'):
            result = pt.kernel(mf, ref, **kw)
        assert result['cisd_dimension'] == 330
        assert result['cisd_fallback_used']
        assert abs(result['e_tot']-ARCHIVE['cases']['c2loc']['e_tot']) < 1.e-9
    else:
        result = pt.kernel(mf, ref, internal=internal, **kw)
        assert result['cepa0_dimension'] == 329
    assert result['projector'] == 'sparse'
    assert residual(mf, ref, result) < 1.e-8
    assert result['e_class'] == pytest.approx(ARCHIVE['cases']['c2loc']['e_class'],
                                              rel=0, abs=1.e-9)


def test_degenerate_spectrum_and_guards():
    act = pt._Active(np.zeros((4, 4)), np.zeros((4,)*4), '++--', 'sparse')
    e, w, root, ci, failed = act.internal(1.e-10, .9, 'error')
    assert not failed and root == 0 and np.count_nonzero(w) == 1
    assert np.all(e == 0.)
    assert_allclose(ci, act.ci, atol=1.e-13)
    with pytest.raises(ValueError, match='singular'):
        act.cepa0(1.e-10, 1.e-10)
    mf, ref, kw = reference(ARCHIVE, 'n2tenloc')
    with pytest.raises(ValueError, match='projector'):
        pt.kernel(mf, ref, projector='approximate', **kw)
    mf.max_memory = 512
    with pytest.raises(MemoryError):
        pt.kernel(mf, ref, **kw)
    mf.max_memory = 4096
    with pytest.raises(MemoryError):
        pt.kernel(mf, ref, **dict(kw, cisd_density=True))


def test_sparse_gpu_ri():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for name, internal in [('n2loc_ri_fc_cisd', 'cisd'), ('n2loc_ri', 'cepa0')]:
        results = []
        for gpu in (False, True):
            mf, ref, kw = reference(SMALL, name, gpu=gpu)
            results.append(pt.kernel(mf, ref, internal=internal, projector='sparse', **kw))
        a, b = results
        assert isinstance(b['mo_coeff'], cp.ndarray)
        assert a['dimensions'] == b['dimensions']
        assert a['e_class'] == pytest.approx(b['e_class'], rel=0, abs=1.e-9)
        assert abs(a['e_tot']-b['e_tot']) < 1.e-9
