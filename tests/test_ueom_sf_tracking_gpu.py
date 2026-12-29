"""Physical crossings, full-CI checks and validation on real paired roots."""
from dataclasses import replace

import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks.ueom_sf_tracking import crossing, heh
from electrolites import ueom_sf_density as sf
from electrolites.ueom_sf_tracking import SFTracker

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')

from benchmarks.ueom_sf_density import solve  # noqa: E402


@pytest.mark.parametrize('method', ['UHF', 'ROHF'])
@pytest.mark.parametrize('center,initial,delta,parities', [
    ('C', 3, -1, [(1, -1), (-1, 1)]),
    ('N', 0, 1, [(1, -1), (1, 1)]),
])
def test_two_way_crossing(method, center, initial, delta, parities):
    records = crossing(method, center)
    assert [r['index'] for r in records] == [[initial, initial+1, initial],
                                              [initial+1, initial, initial+1]]
    assert [r['reflection'] for r in records] == parities
    for record in records:
        assert record['delta_ms'] == delta
        assert record['score_error'] < 1.e-10
        assert .95 < record['score'] < 1.


def test_both_polarizations_against_full_ci():
    errors = heh(gpu=True)
    assert errors['forbidden'] == 0.
    assert max(errors.values()) < 2.e-8, errors


def test_stale_pair_and_threshold_retry():
    def point(r):
        mol = gto.M(atom=f'H 0 0 0; H 0 0 {r}', basis='sto-3g', verbose=0)
        cc = solve(scf.RHF(mol).run(conv_tol=1.e-13).to_uhf())
        return cc, sf.kernel(cc)

    cc, d = point(.74)
    p = d.pairs
    assert p.groups == ((0, 1),) and set(p.delta_ms) == {-1, 1}
    tracker = SFTracker(index=1, threshold=.9999)
    assert tracker.update(cc, p).accepted
    stale = replace(p, energies=p.energies+.1, left_energies=p.left_energies+.1)
    with pytest.raises(RuntimeError, match='residuals'):
        tracker.update(cc, stale)
    rejected = tracker.update(*point(1.3))
    assert not rejected.accepted and rejected.index == 1
    assert 0. < rejected.scores.max() < .9999
    retry = tracker.update(cc, d)
    assert retry.accepted and retry.index == 1
    assert_allclose(retry.scores, [0., 1.], atol=1.e-12, rtol=0.)
