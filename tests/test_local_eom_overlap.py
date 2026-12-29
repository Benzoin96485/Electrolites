"""Reduced IP/EA overlaps against full vectors under independent LMO rotations."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.linalg import block_diag

from electrolites import local_eom as le, local_eom_ri as r, local_ueom_ri as u
from electrolites._local_ueom_space import AttachmentSpace, SpinSpace, _indices


def _space(rng, sector, spin):
    def frame(n, rank=None):
        return np.linalg.qr(rng.normal(size=(n, n)))[0][:, :rank]

    if spin is None:
        n = 4
        blocks = [frame(6, i+1) for i in range(n)]
        if sector == 'IP':
            pairs = {(i, j): frame(6, (3*i+j) % 6) for i in range(n) for j in range(i+1)}
            blocks = [pairs[max(i, j), min(i, j)] for i in range(n) for j in range(n)]
        return le.LocalSpace(sector, frame(n), tuple(blocks))

    occ, v = (frame(5), frame(3)), (6, 8)
    s = int(spin == 'beta')
    a, b = v[s], v[1-s]
    n, m = len(occ[s]), len(occ[1-s])
    if sector == 'IP':
        blocks = [frame(a if same else b, (i+2*j) % 6) for i, j, same in _indices(n, m)]
        return SpinSpace(spin, occ, v, tuple(blocks))
    blocks = [(frame(a, i+1),) for i in range(n)]
    blocks.extend((frame(a, j+1), frame(b, m-j)) for j in range(m))
    return AttachmentSpace(spin, occ, v, tuple(blocks))


def _roots(rng, space, k):
    x, y = rng.normal(size=(2, k, space.size))
    rows = r.LocalRoots if isinstance(space, le.LocalSpace) else u.LocalRoots
    e = np.arange(k)
    return rows(space, e, 0., x, y, np.zeros(k), np.eye(8))


def _expand(t):
    a, b = t.space.expand(t.right), t.space.expand(t.left)
    return le.Roots(t.space, t.energies, 0., a, b, 0*a, 0*b, t.active_mo, None)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
@pytest.mark.parametrize('spin', (None, 'alpha', 'beta'))
@pytest.mark.parametrize('fixed', (True, False))
def test_independent_occupied_frames(sector, spin, fixed, monkeypatch):
    rng = np.random.default_rng(806)
    a, b = (_space(rng, sector, spin) for _ in range(2))
    if fixed:
        b = replace(b, occupied=a.occupied)
    first, second = _roots(rng, a, 3), _roots(rng, b, 5)
    left, right = _expand(first), _expand(second)
    match = le.track(left, right, threshold=.08)
    factors = []
    for x, y in [(left.left, right.left), (left.right, right.right)]:
        norms = np.linalg.norm(x, axis=1)[:, None]*np.linalg.norm(y, axis=1)
        factors.append((x@y.T)/norms)

    def forbidden(*args, **kwargs):
        raise AssertionError('expanded vectors during reduced root tracking')

    monkeypatch.setattr(type(a), 'expand', forbidden)
    monkeypatch.setattr(type(a), 'compress', forbidden)
    target = np.sqrt(abs(factors[0]*factors[1]))
    assert_allclose(first._local_score(second), target, rtol=0., atol=1e-13)
    assert_allclose(second._local_score(first), target.T, rtol=0., atol=1e-13)
    reduced = le.track(first, second, threshold=.08)
    assert_array_equal(reduced.order, match.order)
    assert_array_equal(reduced.accepted, match.accepted)
    assert_allclose(reduced.scores, match.scores, atol=1e-13, rtol=0.)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
@pytest.mark.parametrize('spin', (None, 'alpha', 'beta'))
def test_transport_within_subspaces(sector, spin):
    rng = np.random.default_rng(215)

    def orthogonal(n):
        return np.linalg.qr(rng.normal(size=(n, n)))[0]

    a = _space(rng, sector, spin)
    channels = [(a.nocc, a.nvir)] if spin is None else list(zip(a.nocc, a.nvir))
    m = sum(channels[0])+1
    transform = orthogonal(m) @ np.diag(np.linspace(.7, 1.3, m))
    overlap = np.linalg.inv(transform @ transform.T)
    target, source, changed = [], [], []
    for n, v in channels:
        c = (transform @ orthogonal(m))[:, :n+v]
        target.append(c)
        source.append(c @ block_diag(orthogonal(n), orthogonal(v)))
        changed.append(c.copy())
        changed[-1][:, [0, -1]] = changed[-1][:, [-1, 0]]

    y = replace(_roots(rng, a, 3), active_mo=block_diag(*source))
    anchor = replace(y, active_mo=block_diag(*target))
    invalid = replace(y, active_mo=block_diag(*changed))
    with pytest.raises(ValueError, match='active MO basis'):
        le.track(y, anchor)
    with pytest.raises(ValueError, match='occupied and virtual'):
        y.in_basis(invalid, overlap)
    with pytest.raises(ValueError, match='AO overlap'):
        y.in_basis(anchor, np.eye(m))
    if spin is not None:
        mix = y.active_mo.copy()
        mix[m, 0] = .25
        with pytest.raises(ValueError, match='spin-separated'):
            replace(y, active_mo=mix).in_basis(anchor, overlap)
    aligned = y.in_basis(anchor, overlap)
    s = int(spin == 'beta')
    for i, ((n, v), x, z) in enumerate(zip(channels, source, target)):
        old, new = a.occupied, aligned.space.occupied
        u, w = (old, new) if spin is None else (old[i], new[i])
        assert_allclose(x[:, :n] @ u, z[:, :n] @ w, rtol=0., atol=1e-13)
        if i == s:
            sl = slice(0, n) if sector == 'IP' else slice(n, None)
            k = n if sector == 'IP' else v
            for left, right in ((y.left, aligned.left), (y.right, aligned.right)):
                assert_allclose(x[:, sl] @ left[:, :k].T, z[:, sl] @ right[:, :k].T,
                                rtol=0., atol=1e-13)
                assert_array_equal(left[:, k:], right[:, k:])
    for j, (old, new) in enumerate(zip(a.blocks, aligned.space.blocks)):
        if sector == 'EA' and spin is not None:
            frames = zip(old, new, (s, 1-s))
        else:
            same = spin is None or j < a.nocc[s]*(a.nocc[s]-1)//2
            frames = [(old, new, s if same else 1-s)]
        for q, r1, i in frames:
            n = channels[i][0]
            assert_allclose(source[i][:, n:] @ q, target[i][:, n:] @ r1, rtol=0., atol=1e-13)
    restored = aligned.in_basis(y, overlap)
    assert_allclose(_expand(y).right, _expand(restored).right, rtol=0., atol=1e-12)
    assert_allclose(_expand(y).left, _expand(restored).left, rtol=0., atol=1e-12)
    assert le.track(y, restored).accepted.all()


def test_spin_scan_records():
    from benchmarks.local_ueom_pair import CONTROLS
    from benchmarks.local_ueom_pair_gauge import OUT
    from benchmarks.local_ueom_pair_scan import PROTOCOLS, SCAN, SPINS, SECTORS

    data = json.loads(SCAN.read_text())
    assert data['protocols'] == PROTOCOLS
    records = data['records']
    assert set(records) == {'6-31g', 'def2-svp'}
    controls = json.loads(CONTROLS.read_text())['rows']
    gauge = json.loads(OUT.read_text())['rows']
    for basis, study in records.items():
        assert study['boys']['minimum']['scaled_curvature'] > 0
        assert study['boys']['stationary']['scaled_curvature'] < 0
        rows = study['rows']
        assert len(rows) == 2*len(PROTOCOLS)
        for sector in SECTORS:
            for spin in SPINS:
                key = sector+'_'+spin
                limit = rows['limit_minimum'][key]
                assert limit['full'] == limit['size']
                for label, row in rows.items():
                    item = row[key]
                    if label.startswith(('limit_', 'pno_')):
                        assert row['smallest_aux'] == row['full_aux']
                    assert item['full'] == limit['size']
                    assert (item['size'] < item['full']) == ('restored' in item)
                    selected = item['selected']
                    full = item.get('restored', selected)
                    assert max(full['full_residual']) < 1e-8
                    assert full['match'] == [0, 1] and all(full['accepted'])
                    assert all(selected['accepted']) and min(selected['score']) > .87
                    crossed = (basis, label, key) == ('def2-svp', 'coarse_stationary', 'IP_alpha')
                    assert selected['match'] == ([1, 0] if crossed else [0, 1])
                    if label.startswith('limit'):
                        assert_allclose(selected['energy'], limit['selected']['energy'],
                                        atol=1e-8, rtol=0.)
                if basis == '6-31g':
                    for name, host in [('minimum', 'cpu_min'), ('stationary', 'cpu')]:
                        item = rows['coarse_'+name][key]
                        assert item['size'] == gauge[host][key]['size']
                        assert_allclose(item['selected']['energy'], gauge[host][key]['energy'],
                                        atol=1e-8, rtol=0.)
                else:
                    screened = rows['tight_stationary' if sector == 'IP' else 'pno_stationary'][key]
                    for label, item in [('limit', limit), (sector.lower(), screened)]:
                        archived = controls[label+'_'+key]
                        assert item['size'] == archived['retained']
                        assert_allclose(item['selected']['energy'], archived['energy'],
                                        atol=1e-8, rtol=0.)


def test_somo_auxiliary_domain_record():
    from benchmarks.local_ueom_pair_aux import OUT
    from benchmarks.local_ueom_pair_scan import SCAN

    data = json.loads(OUT.read_text())
    original = json.loads(SCAN.read_text())['records']['6-31g']['frames']['minimum']
    assert_array_equal(np.array(original)[-2:, -1], data['source'])
    assert 0. < data['change'] < 1e-12
    saved, changed = data['saved'], data['zero']
    assert saved['population'] > 0. and changed['population'] == 0.
    assert changed['reduced_pairs'] == [[3, 3]]
    assert changed['aux_somo_diagonal'] == 62
    for label in ('saved', 'restored'):
        row = data[label]
        assert row['aux_somo_diagonal'] == 76 and not row['reduced_pairs']
        assert_allclose(row['energy'], data['canonical']['energy'], atol=1e-9, rtol=0.)
    assert 8e-8 < changed['energy'][0]-saved['energy'][0] < 9e-8
    assert_allclose(saved['energy'], data['restored']['energy'], atol=1e-12, rtol=0.)
