"""Exact spin trees, selected occupations, multiword connections and refinement."""
from dataclasses import replace
from itertools import product
from math import comb, fsum

import numpy as np
import pytest
from pyscf import dft, gto

from electrolites import dftmrci as ci
from electrolites import dftmrci_io as io
from electrolites import mrci


@pytest.fixture(scope='module')
def anchor():
    mol = gto.M(atom='H 0 0 0; H .85 0 0; H 1.23 1.75 .1; H .18 1.7 .03',
                basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='bhandhlyp').run(conv_tol=1e-11)
    return io.from_rks(mf, 'def2-svp-ri')


@pytest.fixture(scope='module')
def links():
    pytest.importorskip('numba')
    from electrolites import _dftmrci_links
    return _dftmrci_links


def test_genealogical_couplings(links):
    for k in (2, 4, 6, 8, 10):
        for spin in range(k//2+1):
            c = links._couplings(k, spin)
            n, m = comb(k, k//2-spin), comb(k, k//2-spin-1) if k > 2*spin else 0
            assert c.shape == (n, n-m)
            np.testing.assert_allclose(c.T @ c, np.eye(n-m), atol=1e-13, rtol=0)
            codes = mrci._expand(np.ones((1, k)), k//2+spin)
            # mrci sorts by beta code, which is the complement of alpha here.
            ss = mrci._spin_square(codes, k, (k//2+spin, k//2-spin))
            np.testing.assert_allclose(ss @ c[::-1], spin*(spin+1)*c[::-1],
                                       atol=2e-13, rtol=0)


@pytest.mark.parametrize('spin', [0, 1, 2])
@pytest.mark.parametrize('model', ['r2016', 'r2016_short'])
def test_independent_construction(links, anchor, spin, model):
    options = dict(nroots=4, nmo=6, spin=spin, model=model, window=np.inf)
    old = ci.kernel(anchor, 4, 4, **options, engine='residue')
    new = ci.kernel(anchor, 4, 4, **options, engine='links')
    assert old.engine == 'residue' and new.engine == 'links'
    np.testing.assert_array_equal(new.configs, old.configs)
    np.testing.assert_allclose(new.e_tot, old.e_tot, atol=2e-11, rtol=0)
    np.testing.assert_allclose(new.weights, old.weights, atol=3e-10, rtol=0)
    ov = old.overlap(new)
    np.testing.assert_allclose(abs(ov), np.eye(4), atol=1e-9, rtol=0)
    for i in range(4):
        np.testing.assert_allclose(new.rdm1(i), old.rdm1(i), atol=1e-9, rtol=0)
        np.testing.assert_allclose(new.rdm1(0, i), old.rdm1(0, i)*ov[0, 0]*ov[i, i],
                                   atol=1e-9, rtol=0)
    np.testing.assert_allclose(new.oscillator_strength(), old.oscillator_strength(),
                               atol=1e-9, rtol=0)


@pytest.mark.parametrize('spin', [0, 1])
def test_unsigned_boundary_crossings(links, spin):
    # Embed the same seven-orbital Hamiltonian into both 64-bit words,
    # including index 63 (the sign bit of the first signed word).
    pos = np.array([0, 1, 62, 63, 64, 65, 66])
    rng = np.random.default_rng(92)
    eps = np.sort(rng.standard_normal(7))
    aux = .15*rng.standard_normal((28, 9))
    gram = aux @ aux.T
    cfg = ci._cas(7, 3, spin, 2000, 6)
    core = np.array([2]*3+[0]*4, dtype=np.int8)
    small = links.build(cfg, core, eps, gram, spin, ci.R2016, ci._correction)
    ref, base = np.zeros((len(cfg), 67), np.int8), np.zeros(67, np.int8)
    ref[:, pos], base[pos] = cfg, core
    energy = np.zeros(67)
    energy[pos] = eps
    p, q = np.tril_indices(7)
    indices = pos[p]*(pos[p]+1)//2 + pos[q]
    eri = np.zeros((indices[-1]+1,)*2)
    eri[np.ix_(indices, indices)] = gram
    large = links.build(ref, base, energy, eri, spin, ci.R2016, ci._correction)
    np.testing.assert_allclose(large[0].toarray(), small[0].toarray(), atol=2e-12, rtol=0)
    i, j, signed = small[-1].T
    p, q = divmod(abs(signed)-1, 7)
    expected = np.sign(signed)*(1+pos[p]*67+pos[q])
    ii, jj, _ = large[-1].T
    np.testing.assert_array_equal(large[-1][np.lexsort((jj, ii))],
                                  np.column_stack((i, j, expected))[np.lexsort((j, i))])


@pytest.mark.parametrize('ddci2', [False, True])
@pytest.mark.parametrize('spin', [0, 1])
def test_selection_against_enumeration(ddci2, spin):
    refs = np.array([[2, 1, 1, 0, 0, 0], [2, 1, 0, 1, 0, 0]], np.int8)
    anchor = np.array([2, 2, 0, 0, 0, 0], np.int8)
    eps = np.array([-.7, -.4, .1, .3, .35, .2])
    for frozen, rank, cutoff in product((0, 1), (1, 2, 4), (.8, 1.6, np.inf)):
        rows = ci._select(refs, anchor, eps, spin, frozen, 6, cutoff, 1000, ddci2, rank)
        expected = set(map(tuple, refs))
        for occ in product(range(3), repeat=6):
            if (sum(occ) != 4 or occ.count(1) < 2*spin or sum(occ[2:]) > rank
                    or (frozen and occ[0] != 2) or min(abs(refs-occ).sum(axis=1)) > 4):
                continue
            if ddci2 and 2-occ[0]+sum(occ[4:]) > 2:
                continue
            if fsum((occ-anchor)*eps) < cutoff:
                expected.add(occ)
        assert set(map(tuple, rows)) == expected
        assert len(rows) == len(expected)


def test_rank_before_cas_and_promotion(anchor):
    # The unrestricted CAS would have over 34 billion M=0 determinants.
    refs = ci._cas(20, 10, 0, 201, 1)
    assert refs.shape == (101, 20)
    with pytest.raises(ValueError, match='max_det'):
        ci._cas(20, 10, 0, 200, 1)
    for rank in [0, 1, 2]:
        res = ci.kernel(anchor, 4, 4, window=np.inf, nmo=7, max_rank=rank)
        assert max(res.configs[:, 2:].sum(axis=1)) == rank
    for settings in (dict(max_rank=-1), dict(max_rank=0, spin=1), dict(engine='guess'),
                     dict(refinement=True), dict(refinement=ci.Refinement(criterion='csf'),
                                                 engine='residue')):
        with pytest.raises(ValueError):
            ci.kernel(anchor, 4, 4, **settings)
    for kw in [dict(max_cycles=1), dict(amplitude=0), dict(target_weight=-1),
               dict(criterion='bad'), dict(nested=1)]:
        with pytest.raises(ValueError):
            ci.Refinement(**kw)


def test_reference_growth_and_matching(anchor):
    options = dict(nroots=3, nmo=7)
    initial = ci.kernel(anchor, 2, 2, **options)
    refine = ci.Refinement(amplitude=.025, max_cycles=3, nested=True, target_weight=1.)
    result = ci.kernel(anchor, 2, 2, refinement=refine, **options)
    assert result.stop_reason in ('max_cycles', 'stationary')
    assert len(result.history) >= 2 and result.nref > initial.nref
    assert set(map(tuple, initial.configs)) <= set(map(tuple, result.configs))
    np.testing.assert_allclose(result.history[0].e_tot, initial.e_tot, atol=1e-12)
    for earlier, later in zip(result.history, result.history[1:]):
        assert earlier.nref < later.nref and earlier.ncsf <= later.ncsf
        assert np.all(later.e_tot <= earlier.e_tot+2e-12)
        np.testing.assert_array_equal(np.sort(later.assignment), np.arange(3))
        assert min(later.matched_weight) > .5
        assert np.linalg.norm(later.overlap, 2) <= 1+1e-12
    rotated = replace(result, coefficients=result.coefficients[:, [2, 0, 1]])
    np.testing.assert_allclose(result.overlap(rotated), np.eye(3)[:, [2, 0, 1]], atol=1e-12)
    with pytest.raises(ValueError):
        initial.overlap(replace(result, spin=1))


def test_reselect_small_reference_and_cycles(anchor):
    result = ci.kernel(anchor, 4, 4, nroots=4, nmo=6,
                       refinement=ci.Refinement(max_cycles=2, amplitude=1.))
    assert len(result.history) == 2
    assert result.nref < result.history[0].nref
    assert len(result.e_ref) == 4
    with pytest.raises(ValueError, match='fewer selected'):
        ci.kernel(anchor, 2, 2, nmo=3, frozen=1, window=np.inf, nroots=5)


def test_fixed_pair_phase(links, anchor):
    # Freeze MO 1 between two changing indices. Its creator crosses
    # an odd number of electrons in the open-shell component.
    small = ci.kernel(anchor, 3, 4, refs=[[2, 2, 0], [1, 2, 1], [0, 2, 2]],
                      nmo=3, window=0., engine='links')
    assert list(small.space.active) == [0, 2]
    full = ci.kernel(anchor, 3, 4, nmo=3, nroots=6, engine='residue')
    ov = small.overlap(full)
    np.testing.assert_allclose(ov @ ov.T, [[1.]], atol=1e-12)
    # Reconstruct the small-space density using the full set of states.
    dm = sum(ov[0, i]*ov[0, j]*full.rdm1(i, j) for i, j in product(range(6), repeat=2))
    np.testing.assert_allclose(dm, small.rdm1(), atol=1e-11, rtol=0)


def test_reuse_reference_block_with_noncontiguous_occupied(links, anchor, monkeypatch):
    # Reuse a 4-determinant reference for a 9-determinant CI. MO 1
    # qualifies as fixed in the reference alone.
    refs = [[2, 2, 0], [1, 2, 1], [0, 2, 2]]
    settings = dict(nmo=3, nroots=3, window=np.inf, refs=refs)
    old = ci.kernel(anchor, 3, 4, engine='residue', **settings)
    embed = links._embed
    calls = []

    def check(ref, active, *args):
        calls.append((list(ref.active), list(active)))
        return embed(ref, active, *args)

    monkeypatch.setattr(links, '_embed', check)
    new = ci.kernel(anchor, 3, 4, engine='links', **settings)
    assert calls == [([0, 2], [0, 1, 2])]
    assert new.ndet == 9
    np.testing.assert_allclose(new.e_tot, old.e_tot, atol=1e-12, rtol=0)
    overlap = old.overlap(new)
    np.testing.assert_allclose(abs(overlap), np.eye(3), atol=1e-11)
    for i, j in product(range(3), repeat=2):
        np.testing.assert_allclose(old.rdm1(i, j), new.rdm1(i, j)*overlap[i, i]*overlap[j, j],
                                   atol=1e-11, rtol=0)
