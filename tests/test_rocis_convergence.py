"""Check compact projection against determinant overlaps and complete CI matrices."""
from dataclasses import replace
from functools import lru_cache
import json

import numpy as np
import pytest
from scipy.linalg import block_diag

from benchmarks.rocis_dft_orca import DATA, build, reference
from benchmarks.rocis_pno_orca import DATA as PNO_DATA
from electrolites import rocis, rocis_convergence as convergence, rocis_rixs, rocis_soc

CASES = json.loads(DATA.read_text())
NH2, CH2 = 'bands/nh2-pbe0-outer-d', 'large/ch2-b3-d'
CORE = rocis.CorePNO(core=(0,), project_dft=True)
WINDOW = (0, 0, 0, -1)


@lru_cache(maxsize=6)
def _mf(name, fit=False):
    mf = build(reference(CASES[name]['input']), level=2)
    if fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=150)


def _basis(result):
    return result['transform'], result['determinants'], result['active']


def _slater(a, b):
    """Overlap by determinants of occupied spin-orbital overlap minors."""
    left, right = _basis(a), _basis(b)
    info = b['pno']
    m = block_diag(np.eye(len(left[2])-len(info['virtual'])), info['rotation'])
    spin = block_diag(m, m)

    def occupied(basis):
        n = 2*len(basis[2])
        return np.array([[j for j in range(n) if d & (1 << j)] for d in basis[1]])

    i, j = occupied(left), occupied(right)
    minors = spin[i[:, None, :, None], j[None, :, None, :]]
    return left[0].T @ np.linalg.det(minors) @ right[0]


@pytest.mark.parametrize('name,change', [
    (name, change) for name in (NH2, CH2, 'large/h5-b3-j', 'large/h6-pbe-d')
    for change in ((0, 1) if name == NH2 else (-1, 0, 1))])
@pytest.mark.parametrize('fock', ['hf', 'reference'])
def test_matrix(name, change, fock):
    mf = _mf(name)
    last = int(np.flatnonzero(mf.mo_occ)[-1])
    opts = dict(spin_change=change, orbwin=(0, last, 0, last+6),
                dftcis=(.37, .69, .25), block_size=3)
    if change < 0:
        end = int(np.flatnonzero(mf.mo_occ == 2)[-1])
        opts.update(lower_space='contracted', orbwin=(0, end, 0, last+6))
    a = rocis.matrices(mf, **opts)
    sel = replace(CORE, virtual_fock=fock, cutoff=0.)
    b = rocis.matrices(mf, pno=sel, **opts)
    cutoff = np.mean(b['pno']['occupations'][2:4])
    d = rocis.matrices(mf, pno=replace(sel, cutoff=cutoff), **opts)
    assert d['pno']['retained'] == 3
    for reduced in (b, d):
        q = _slater(a, reduced)
        fast = convergence._embedding(_basis(a), _basis(reduced), reduced['pno'])
        np.testing.assert_allclose(fast, q, atol=1.e-12)
        np.testing.assert_allclose(q.T @ q, np.eye(len(q.T)), atol=1.e-12)
        np.testing.assert_allclose(reduced['hamiltonian'], q.T @ a['hamiltonian'] @ q,
                                   atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('kind', ['ia', 'isa', 'is', 'sa', 'ista', None])
def test_class_selection_and_fitted_integrals(kind):
    mf = _mf(CH2, fit=True)
    opts = dict(classes=[kind] if kind else None, dftcis='default',
                orbwin=(0, 0, 3, 4, 0, 12), block_size=1)
    a = rocis.matrices(mf, **opts)
    b = rocis.matrices(mf, pno=replace(CORE, cutoff=1.e-8), **opts)
    q = _slater(a, b)
    assert 0 < b['pno']['retained'] < 8
    np.testing.assert_allclose(b['hamiltonian'], q.T @ a['hamiltonian'] @ q,
                               atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('method', ['b3', 'hf'])
def test_executable_series(method):
    from benchmarks.rocis_projection import series
    data = json.loads(PNO_DATA.read_text())
    rows = {k: data[f'sweep1/nh2-{method}-{k}'] for k in ('full', '0', '11', '7')}
    result = series(rows)
    for item in result.values():
        assert item['after'] == item['retained']
        assert item['shift_error'] < 3.e-6
        assert item['projection_error'] < 1.e-10 and item['strength_error'] < 1.e-9
        np.testing.assert_allclose(np.add(item['truncation'], item['rebuilding']),
                                   item['total'], atol=1.e-14)
        if method == 'hf':
            assert max(map(abs, item['rebuilding'])) < 1.e-10
    assert result['0']['after'] == result['0']['before'] == 19
    assert max(map(abs, result['0']['truncation'])) < 1.e-10
    if method == 'b3':
        assert max(map(abs, result['0']['rebuilding'])) > .01
        assert result['11']['min_weight'] < .15


def test_overlaps_and_transitions():
    mf = _mf(NH2)
    opts = dict(orbwin=WINDOW, dftcis='default', origin=(.23, .77, -.1))
    audit = convergence.analyze(mf, pno=CORE, cutoffs=[0., 1.e-11, 1.e-7], **opts)
    assert audit['backend'] == 'cpu'
    ref = rocis.analyze(mf, **opts)
    for key in ('ground_shift', 'reference_weight', 'energy', 'f_length'):
        np.testing.assert_allclose(audit['reference'][key], ref[key], atol=1.e-11)
    for i, point in enumerate(audit['points']):
        n = point['projected']['dimension']
        assert point['matrix_error'] < 1.e-10
        for field in ('projected_overlap', 'rebuilt_overlap'):
            p = point[field]
            np.testing.assert_allclose(p.sum(axis=0), np.ones(n), atol=1.e-10)
            np.testing.assert_allclose(p.sum(axis=1), point['retained_weight'], atol=1.e-10)
        if i == 0:
            np.testing.assert_allclose(point['rebuilt']['f_length'], ref['f_length'],
                                       atol=1.e-10, rtol=0.)
        else:
            prev = audit['points'][i-1]
            assert n < prev['projected']['dimension']
            assert np.max(point['retained_weight']-prev['retained_weight']) < 1.e-10
    short = convergence.analyze(mf, 4, pno=CORE, **opts)['points'][0]
    assert short['projected_overlap'].shape == (5, 5)
    np.testing.assert_allclose(short['retained_weight'],
                               audit['points'][1]['retained_weight'][:5], atol=1.e-10)


def test_localized_core_and_two_donors():
    from benchmarks.rocis_pno import options, reference, solve
    row = json.loads(PNO_DATA.read_text())['sweep1/both-b3-11']
    mf = solve(reference(row['input']))
    opts = options(row)
    opts['pno'] = replace(opts['pno'], localize=True, project_dft=True)
    point = convergence.analyze(mf, 5, **opts)['points'][0]
    assert point['pno']['core_rotation'].shape == (2, 2)
    assert 1 < point['pno']['retained'] < row['before']
    assert point['matrix_error'] < 1.e-10


def test_augmented_space():
    mf = _mf(NH2)
    sel = replace(CORE, include_virtual=(5, 6, 8), cutoff=1.e-7)
    opts = dict(orbwin=WINDOW, dftcis='default')
    short = convergence.analyze(mf, 5, pno=sel, **opts)['points'][0]
    info = short['pno']
    assert info['retained'] > info['pno_rank']
    assert short['matrix_error'] < 1.e-10
    r = info['rotation']
    np.testing.assert_allclose((r @ r.T)[[0, 1, 3]], np.eye(len(r))[[0, 1, 3]], atol=1.e-10)


def test_paired_orbital_exports():
    from benchmarks.rocis_projection import _rotation
    rng = np.random.default_rng(14159)
    parent = rng.standard_normal((9, 9))
    q = np.linalg.qr(rng.standard_normal((6, 4)))[0]
    reduced = np.column_stack([parent[:, 2::-1], parent[:, 3:] @ q, np.zeros((9, 2))])
    np.testing.assert_allclose(_rotation(parent, reduced, 6, 4), q, atol=1.e-12)
    reduced[:, 4] += 1.e-3*parent[:, 1]
    with pytest.raises(ValueError, match='isometry'):
        _rotation(parent, reduced, 6, 4)


def test_no_parent_ci(monkeypatch):
    mf = _mf(CH2)
    opts = dict(orbwin=(0, 4, 0, -1), dftcis='default', block_size=3)
    parent = rocis.matrices(mf, **opts)
    seen = []
    project = rocis._project

    def count(f, eri, spec):
        seen.append(spec['ncsf'])
        return project(f, eri, spec)

    monkeypatch.setattr(rocis, '_project', count)
    limit = .5*parent['workspace_mb']
    with pytest.raises(MemoryError):
        rocis.matrices(mf, max_memory=limit, **opts)
    b = rocis.matrices(mf, max_memory=limit, pno=replace(CORE, cutoff=1.e-7), **opts)
    assert seen == [b['dimension']] and b['dimension'] < parent['dimension']
    assert b['workspace_mb'] < limit
    with pytest.raises(MemoryError):
        convergence.analyze(mf, 3, pno=CORE, max_memory=limit, **opts)


def test_full_rank_rixs_and_soc():
    mf = _mf(NH2)
    opts = dict(orbwin=(0, 0, 1, 3, 0, 8), dftcis='default', higher=8)
    for module in (rocis_soc, rocis_rixs):
        a = module.analyze(mf, **opts)
        b = module.analyze(mf, pno=replace(CORE, cutoff=0.), **opts)
        assert b['pno']['project_dft']
        for key in ('root_energy', 'energies'):
            np.testing.assert_allclose(a[key], b[key], atol=1.e-10, rtol=0.)
        if module is rocis_rixs:
            for key in ('intermediate', 'inelastic'):
                np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize('cutoffs', [[], -1., [True], [0., -1.], [[1.e-11]], [np.nan]])
def test_cutoff_guard(cutoffs):
    with pytest.raises(ValueError, match='cutoff'):
        convergence.analyze(None, pno=CORE, cutoffs=cutoffs)


def test_guards():
    from pyscf import scf
    mf = _mf(NH2)
    with pytest.raises(ValueError, match='CorePNO'):
        convergence.analyze(mf, pno=True)
    with pytest.raises(ValueError, match='boolean'):
        replace(CORE, project_dft=1)
    with pytest.raises(ValueError, match='requires DFT'):
        rocis.analyze(scf.ROHF(mf.mol).run(), pno=CORE)
    with pytest.raises(ValueError, match='only .* roots'):
        convergence.analyze(mf, 12, orbwin=WINDOW, dftcis='default', pno=CORE,
                            cutoffs=[0., 1.e-7])
