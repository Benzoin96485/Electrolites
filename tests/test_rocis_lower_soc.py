"""Published spin-orbit couplings of S-1 closed-to-virtual functions."""
import numpy as np
import pytest

from benchmarks import rocis_lower_soc as bench
from electrolites import _rocis_matrix, _rocis_soc, rocis


def _sectors(s, changes):
    occ = np.array([2]*3+[1]*s+[0])
    out = {}
    for change in changes:
        spec = rocis.space(occ, (0, 2, 3, -1), None, change, 4000,
                           'contracted' if change < 0 else 'singles')
        dets, u, labels = rocis.basis(spec)
        orbitals, weights, singles, _ = _rocis_matrix.links(dets, spec['occupation'])
        out[change] = dict(energy=np.zeros(len(labels)), spin=spec['spin']/2, coeff=u,
                           determinants=dets, links=(orbitals % len(occ), weights, singles))
    z = np.zeros((3, len(occ), len(occ)))
    z[:, :3, :3] = np.random.default_rng(3).normal(size=(3, 3, 3))
    return occ, out, z-z.transpose(0, 2, 1)


@pytest.mark.parametrize('s', [2, 3, 4, 5])
def test_strengths(s, monkeypatch):
    occ, sectors, z = _sectors(s, (0, -1))
    high, low = sectors[0], sectors[-1]
    u = bench.triplet_sum(high['determinants'], occ, len(occ))
    np.testing.assert_allclose(np.linalg.norm(high['coeff'].T @ u, axis=0), 1, atol=1.e-12)
    np.testing.assert_allclose(u.T @ u, np.eye(3), atol=1.e-12)
    expected = bench.strengths(s)

    def total(columns):
        _, soc, _ = _rocis_soc.operators(sectors, z, np.zeros_like(z))
        first = (s+1)*len(high['energy'])
        low_block = soc[:, first:][:, columns]
        # Both triangles for S with S-1, one for S-1 with itself.
        return (2*np.linalg.norm(low_block[:first])**2
                + np.linalg.norm(low_block[first:])**2)/np.vdot(z, z)
    virtual, opened = slice(-3*(s-1), None), slice(0, 3*(s-1))
    assert total(virtual) == pytest.approx(expected['virtual'], abs=1.e-12)
    before = total(opened)
    monkeypatch.setattr(_rocis_soc, '_adjacent', bench.orca_adjacent(
        _rocis_soc._adjacent, low['determinants'], occ))
    assert total(virtual) == pytest.approx(expected['orca'], abs=1.e-12)
    assert total(opened) == pytest.approx(before, abs=1.e-12)


@pytest.mark.parametrize('s', [2, 3, 4, 5])
def test_higher_strength(s):
    _, sectors, z = _sectors(s, (0, 1))
    _, soc, _ = _rocis_soc.operators(sectors, z, np.zeros_like(z))
    first = (s+1)*len(sectors[0]['energy'])
    total = 2*np.linalg.norm(soc[:first, first:])**2+np.linalg.norm(soc[first:, first:])**2
    assert total/np.vdot(z, z) == pytest.approx(bench.strengths(s)['higher'], abs=1.e-12)


@pytest.mark.parametrize('system', bench.SYSTEMS)
def test_orca_sum_rules(system):
    s = bench.SYSTEMS[system]
    x, m = bench.strengths(s), bench.moments(bench.load(), system)
    assert m['ratio'] == pytest.approx(1+x['orca']/(s*x['open']), abs=m['ratio_bound'])
    assert 1+x['virtual']/(s*x['open'])-m['ratio'] > .05
    assert m['higher'] == pytest.approx(x['higher'], abs=m['higher_bound'])
