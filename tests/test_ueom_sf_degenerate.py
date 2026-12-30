"""Independent SF spin sectors, response transformations and triplet limit."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf.cc import eom_uccsd
import pytest

from benchmarks import ueom_sf_degenerate as bench
from benchmarks.ueom_sf_projected import transport
from electrolites import _eom_degenerate as dense
from electrolites import ueom_sf_degenerate as sf
from electrolites._ueom_sf_left import SpinFlipPairs


def _pairs(energies=(1., 1., 2.), *, upper=False):
    t = (np.zeros((1, 2)),)*2
    n = len(energies)
    sl, size, full = sf._sector(t, 1 if upper else -1)
    assert size == 3 and full == 6 and n <= size
    keep = np.concatenate([np.arange(q.start, q.stop) for q in sl])
    rows = np.eye(full)[keep[:n]]
    e = np.array(energies)
    p = SpinFlipPairs(e, np.full(n, 1 if upper else -1), rows, rows.copy(), e.copy(),
                      np.zeros(n), np.zeros(n), (tuple(range(n)),), n)
    return t, p


def test_consecutive_within_spin_and_inverse_basis():
    t, a = _pairs()
    _, b = _pairs(upper=True)
    take = [0, 3, 1, 4, 2, 5]
    def interleave(name):
        return np.concatenate([getattr(p, name) for p in (a, b)])[take]
    p = SpinFlipPairs(*(interleave(k) for k in ('energies', 'delta_ms', 'right', 'left',
                                               'left_energies', 'right_residual', 'left_residual')),
                      ((0, 1, 2, 3), (4, 5)), 6)
    s = np.array([[1., -.3], [.4, 1.6]])
    for delta, ref in ((-1, a), (1, b)):
        sub, dim, n = sf._window(t, p, (0, 1), delta, s)
        assert dim == n == 3 and sub.condition == pytest.approx(1.)
        assert sub.gap == 1. and sub.spread == 0.
        assert_allclose(sub.right, s.T @ ref.right[:2], atol=1.e-14)
        assert_allclose(sub.left, np.linalg.inv(s) @ ref.left[:2], atol=1.e-14)
        assert_allclose(sub.left @ sub.right.T, np.eye(2), atol=1.e-14)


@pytest.mark.parametrize('e,reason', [
    ((1., 1.), 'bracket'), ((1., 1., 1.), 'complete'), ((1., 1., 1.+1.e-8), 'isolated'),
    ((1., 1.001, 2.), 'not degenerate'), ((1., .9, 2.), 'increasing'),
])
def test_reject_incomplete_or_nonisolated(e, reason):
    t, p = _pairs(e)
    with pytest.raises(ValueError, match=reason):
        sf._window(t, p, (0, 1), -1, None)


def test_bad_spin_pairs_and_basis():
    t, p = _pairs()
    with pytest.raises(ValueError, match='exceed'):
        sf._window(t, p, (0, 1), 1, None)
    a = replace(p, left=p.left*2.)
    with pytest.raises(ValueError, match='biorthogonal'):
        sf._window(t, a, (0, 1), -1, None)
    x = np.array([1.e-5, 1.e5, 1.])[:, None]
    with pytest.raises(ValueError, match='ill-conditioned'):
        sf._window(t, replace(p, right=x*p.right, left=p.left/x), (0, 1), -1, None)
    with pytest.raises(ValueError, match='mix directions'):
        sf._window(t, replace(p, delta_ms=-p.delta_ms), (0, 1), 1, None)


@pytest.mark.parametrize('indices,kw', [
    ([0], {}), ([0, 2], {}), ([True, 2], {}), ([1, 2], dict(basis=np.ones((2, 2)))),
    ([0, 1], dict(basis=1.j*np.eye(2))), ([0, 1], dict(z_tol=0.)),
    ([0, 1], dict(delta_ms=0)), ([0, 1], dict(delta_ms=True)),
])
def test_invalid_options_before_allocating(indices, kw):
    for driver, args in ((sf.kernel, (None,)), (sf.from_pairs, (None, None))):
        with pytest.raises(ValueError):
            driver(*args, indices, **kw)


def test_reject_full_jacobian_before_building_indices():
    from types import SimpleNamespace

    t = (np.empty((55, 220)), np.empty((51, 224)))
    mc = SimpleNamespace(max_memory=16000, mol=SimpleNamespace(nao=275))
    keep, _, dim = sf._sector(t, -1)
    with pytest.raises(MemoryError, match='subspace'):
        dense.solve(mc, None, True, True, 'SF', (1, 2), keep, dim, None, None)


@pytest.mark.parametrize('occ,virt', [((1, 1), (2, 2)), ((3, 2), (3, 4)), ((4, 2), (2, 3))])
def test_disjoint_sector_order_and_transport(occ, virt):
    gen = np.random.default_rng(74)
    t = tuple(np.zeros((i, a)) for i, a in zip(occ, virt))
    nmo = tuple(i+a for i, a in zip(occ, virt))
    k = set()
    for delta in (-1, 1):
        slices, size, n = sf._sector(t, delta)
        ids = np.concatenate([np.arange(q.start, q.stop) for q in slices])
        assert len(ids) == size and not k.intersection(ids)
        k.update(ids)
        v = np.zeros(n)
        v[ids] = gen.normal(size=len(ids))
        one, two = eom_uccsd.vector_to_amplitudes_eomsf(v, nmo, occ)
        outside = ((one[1], two[0], two[3]) if delta == -1 else (one[0], two[1], two[2]))
        assert all(not x.any() for x in outside)
        blocks = [tuple(np.linalg.qr(gen.normal(size=(a, a)))[0] for a in s)
                  for s in (occ, virt)]
        w = transport(v, nmo, occ, *blocks)
        assert np.linalg.norm(w) == pytest.approx(np.linalg.norm(v))
        assert not np.delete(w, ids).any()
        back = [tuple(a.T for a in q) for q in blocks]
        assert_allclose(transport(w, nmo, occ, *back), v, atol=2.e-14, rtol=0)
    assert k == set(range(n))


def test_triplet_ci_for_all_displacements_and_spin_fields():
    records = json.loads(bench.ARCHIVE.read_text())
    assert set(records) == set(bench.CASES)
    record = records['h3']
    mol = bench.molecule('h3')
    ci = np.linalg.eigvalsh(bench.triplet_ci(mol, 1))
    assert_allclose(record['energy'], np.tile(ci[:2], (2, 1)), atol=5.e-11, rtol=0)
    for name, probes, step in zip(('gradient', 'density'),
                                  (bench.directions(mol), bench.probes(mol)), bench.STEPS):
        for axis, probe in enumerate(probes):
            for j, shift in enumerate(bench.SHIFTS):
                displaced = mol.copy()
                potential = None
                if name == 'gradient':
                    displaced.set_geom_(mol.atom_coords()+shift*step*probe, unit='Bohr')
                else:
                    potential = shift*step*probe
                for k, delta in enumerate((-1, 1)):
                    energy = np.linalg.eigvalsh(bench.triplet_ci(displaced, delta, potential))[:2]
                    expected = record[name][axis][j][k]
                    assert_allclose(energy, sorted(expected), atol=5.e-11, rtol=0)


def test_triangle_plane_from_independent_triplet_splitting():
    axes, gaps = bench.triangle_splitting()
    vectors = axes.reshape(2, -1)
    assert_allclose(vectors @ vectors.T, np.eye(2), atol=1.e-14)
    assert_allclose(axes.sum(axis=1), 0., atol=1.e-14)
    positions = bench.molecule('h3').atom_coords()
    assert_allclose(vectors @ positions.ravel(), 0., atol=1.e-14)
    assert_allclose(np.cross(positions, axes).sum(axis=1), 0., atol=1.e-14)
    assert_allclose(gaps, .43027807717, atol=1.e-10, rtol=0)
