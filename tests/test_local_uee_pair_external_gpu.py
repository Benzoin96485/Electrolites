"""CPU and A100 amplitudes, mixed self-energies and adaptive UHF EE spaces."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks.local_uee_pair_external import _reference
from electrolites import local_uee_pair as ee, local_ueom_pair as pair
from test_local_ee_pair_links_gpu import backend
from test_local_ueom_pair_gpu import mf, solver

__all__ = ['backend', 'mf', 'solver']


def test_estimates_and_amplitudes(backend, solver):
    ref = pair.from_dlpno(solver)
    host = ee.Problem(ref, mode='projected', batch_mb=128.)
    device = ee.Problem(ref, mode='projected', batch_mb=128., **backend)
    space = host.local_space()
    options = dict(nroots=2, tol=1e-9, max_cycle=160, max_space=60, add=2,
                   target=.001, max_steps=2, coverage=.9, weight='amplitude')
    a, b = [p.refine(space, **options) for p in (host, device)]
    assert len(a.steps) == len(b.steps) == 3
    assert a.warnings == b.warnings
    for x, y in zip(a.steps, b.steps):
        assert x.space.size == y.space.size
        assert_allclose(x.energies, y.energies, atol=1e-9, rtol=0.)
        assert_allclose(x.full_residual, y.full_residual, atol=1e-9, rtol=0.)
        z, w = x.external, y.external
        for name in ('pair_shifts', 'pair_gaps', 'pair_bounds', 'spectrum', 'right_norm',
                     'left_norm', 'pair_left_residual', 'pair_right_residual'):
            assert_allclose(getattr(z, name), getattr(w, name), atol=1e-8, rtol=0.)
        assert_array_equal(z.strong, w.strong)
        phase = np.sign(np.sum(x.right*x.space.project(y.space, y.right), axis=1))
        assert_allclose(z.effective, phase[:, None]*w.effective*phase, atol=1e-9, rtol=0.)
        print(backend['backend'], 'UHF EE', x.space.size, 'energy',
              np.max(abs(x.energies-y.energies)), 'shift', np.max(abs(z.shift-w.shift)),
              'spectrum', np.max(abs(z.spectrum-w.spectrum)))
    for u, v in zip(a.matches, b.matches):
        assert_array_equal(u.order, v.order)
        assert_allclose(u.scores, v.scores, atol=1e-9, rtol=0.)
    if device.graph_info:
        assert device.graph_info.replays > 0 and not device.graph_info.fallback


def test_degenerate_nh(backend):
    """A true double degeneracy must survive arbitrary device root rotations."""
    ref, _, _ = _reference('nh')
    host = ee.Problem(ref, mode='projected', batch_mb=128.)
    device = ee.Problem(ref, mode='projected', batch_mb=128., **backend)
    space = host.local_space()
    options = dict(nroots=6, tol=1e-9, max_cycle=160, max_space=90, add=3,
                   target=.001, max_steps=3, coverage=.9, weight='amplitude',
                   tie_tol=1e-8)
    a, b = [p.refine(space, **options) for p in (host, device)]
    for x, y in zip(a.steps, b.steps):
        print(backend['backend'], 'NH sizes', x.space.size, y.space.size, 'spectrum',
              np.max(abs(x.external.spectrum-y.external.spectrum)))
        assert x.space.size == y.space.size
        assert_allclose(x.energies, y.energies, atol=1e-8, rtol=0.)
        assert_allclose(x.external.spectrum, y.external.spectrum, atol=1e-8, rtol=0.)
        for key in x.space.frames:
            for q, r in zip(x.space.frames[key], y.space.frames[key]):
                assert_allclose(q @ q.T, r @ r.T, atol=1e-8, rtol=0.)
    for path in (a, b):
        assert [x.space.size for x in path.steps] == [136, 163, 246, 382]
        e = path.steps[-1].energies
        assert max(abs(e[0]-e[1]), abs(e[3]-e[4])) < 1e-8
        assert any('near-degenerate' in w for w in path.warnings)
        assert not path.matches[0].accepted[:2].any()
        assert path.matches[0].accepted[2] and path.matches[0].order[2] == 4
