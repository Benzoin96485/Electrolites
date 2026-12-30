"""Independent local source VJPs and the amplitude-only device schedule."""
from types import SimpleNamespace

import numpy as np
import pytest

from electrolites.dlpno import reverse as ad
from electrolites.dlpno.local_projection import projection_bars
from electrolites.dlpno.open_ccsd_batch import BatchPlan
from electrolites.dlpno.open_ccsd_groups import _project_vectors, _projections, _ring_right
from electrolites.dlpno.open_overlap import mp2_row


def _compare(new, original, inputs, rng):
    np.testing.assert_allclose(new.v, original.v, rtol=2e-13, atol=2e-13)
    graph, reference = (ad.Linearization([out], inputs) for out in (new, original))
    for _ in range(2):
        z = rng.normal(size=new.shape)
        for a, b in zip(graph([z]), reference([z]), strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-13, atol=2e-12)
    return graph


@pytest.mark.parametrize('batch', [(), (5,)])
def test_shared_projection_all_selected_paths(batch):
    rng = np.random.default_rng(746)
    s = rng.normal(size=batch+(3, 7))
    t = rng.normal(size=batch+(7, 7))
    z = rng.normal(size=batch+(3, 3))
    tr = lambda x: x.swapaxes(-2, -1)
    ref = (z @ s @ tr(t) + tr(z) @ s @ t, tr(s) @ z @ s,
           (z*(s @ t @ tr(s))).sum(axis=(-2, -1)))
    for flags in np.ndindex(2, 2, 2):
        local_t = t if flags[0] or flags[2] else None
        bars = projection_bars(s, local_t, z, *flags)
        for needed, val, expected in zip(flags, bars, ref, strict=True):
            if needed:
                np.testing.assert_allclose(val, expected, atol=2e-13)
            else:
                assert val is None


def test_ordered_mp2_row_with_shared_neighbors_and_independent_amplitudes():
    rng = np.random.default_rng(2073)
    var = lambda *s: ad.Variable(rng.normal(size=s))
    a, b, fi, fj = var(3), var(2), var(), var()
    g, t, u, v = var(5, 5), var(5, 5), var(7, 7), var(3, 3)
    s, r, w, zero = var(5, 7), var(5, 3), var(), ad.Variable(np.array(0.))
    links = [((3, 1), 0, w), ((0, 2), 1, w), ((3, 1), 0, zero)]
    state = SimpleNamespace(_sp=lambda _: 0, ea=[SimpleNamespace(fock=ad.diag(a))],
                            eb=[SimpleNamespace(fock=ad.diag(b))],
                            _fdiag=lambda i: (fi, fj)[i], S=lambda _, q: (s, r)[q],
                            _mp2_links=lambda i, j: links, T2={(0, 1): t, (3, 1): u, (0, 2): v})
    ix = np.where(np.triu(np.ones((5, 5), dtype=bool), 2))
    new = mp2_row(state, (0, 1), ix, g)
    e = ad.concatenate([a, b])
    ref = g + (e[:, None]+e[None, :]-fi-fj)*t
    for key, q, weight in links:
        x = state.S(0, q)
        ref = ref - weight*(x @ state.T2[key] @ x.T)
    for inputs in ([g, t, a, b, fi, fj, s, r, u, v, w, zero], [t, u, v], [s, r, w, zero]):
        _compare(new, ref[ix], inputs, rng)


def test_ragged_ccsd_projections_include_both_overlap_occurrences():
    rng = np.random.default_rng(893)
    var = lambda *s: ad.Variable(rng.normal(size=s))
    matrices = [(var(4, n), var(n, n)) for n in (3, 6, 2)]
    matrices.append(matrices[0])
    for exchange in (False, True):
        rows = [(x.T, k) if exchange else (x, k) for x, k in matrices]
        new = _projections(rows, exchange=exchange)
        ref = ad.concatenate([(x @ (g.T if exchange else g) @ x.T)[None] for x, g in matrices])
        _compare(new, ref, [v for row in matrices[:-1] for v in row], rng)
    rows = [(var(4, n), var(m, n), var(m, 5)) for m, n in ((3, 5), (6, 2), (2, 3))]
    ref = ad.concatenate([(x @ g.T @ y)[None] for x, g, y in rows])
    _compare(_ring_right(rows), ref, [v for row in rows for v in row], rng)


@pytest.mark.parametrize('total', [False, True])
def test_ragged_singles_symbolic_transpose(total):
    rng = np.random.default_rng(856)
    x = ad.Variable(rng.normal(size=11))
    a, b = [ad.Variable(rng.normal(size=(4, n))) for n in (4, 7)]
    base = ad.Variable(rng.normal(size=4))
    rows = [(a, x[:4]), (b, x[4:]), (a, x[:4])]
    new = _project_vectors(rows, base if total else None)
    products = [mat @ v for mat, v in rows]
    ref = sum(products, base) if total else ad.concatenate([u[None] for u in products])
    _compare(new, ref, [x, a, b, base], rng)
    linear = _compare(new.ravel(), ref.ravel(), [x], rng)
    plan = BatchPlan(linear)
    z = rng.normal(size=new.size)
    np.testing.assert_allclose(plan.apply_numpy(z), linear([z])[0], atol=2e-13)


def test_screened_triplets_keep_nonzero_sources_and_distinct_rank_cuts(monkeypatch):
    from benchmarks.dlpno_open_local import driver, signature
    from benchmarks.dlpno_open_triples import _solve

    def solve(shift):
        parent = driver(dz=shift)
        # Two nonempty screened triplets and two empty spin sectors.
        parent.opt['T_CUT_TRIPLES_WEAK'] = 3.e-5
        _solve(parent)
        return parent

    center = solve(0.)
    assert abs(center.e['t_screened']) > 1.e-5
    monkeypatch.setenv('DLPNO_OPEN_SHARE_TNO', '0')
    original = center.nuc_grad_method()
    ref = original.kernel()
    monkeypatch.setenv('DLPNO_OPEN_SHARE_TNO', '1')
    method = center.nuc_grad_method()
    g = method.kernel()
    src = method.diagnostics['triples_sources']
    assert src['screened_source_triplets'] == 2
    assert src['reused_spectra'] == len(center.trip) and not src['shared_t0']
    assert src['reverse_tiles'] < src['tiles']
    np.testing.assert_allclose(g, ref, rtol=0, atol=2.e-10)
    h = 1.e-4
    plus, minus = solve(h), solve(-h)
    assert signature(center) == signature(plus) == signature(minus)
    assert center._benchmark_passes == plus._benchmark_passes == minus._benchmark_passes
    _, unscaled, scaled = center._benchmark_passes
    assert [row[-1] for row in unscaled] != [row[-1] for row in scaled]
    fd = (plus.e['tot']-minus.e['tot'])/(2*h)
    assert abs(g[1, 2]-fd) < 2.e-8


def test_closed_screen_replays_only_discarded_t0_triplets(monkeypatch):
    from pyscf import gto, scf
    from electrolites.dlpno import triples_adjoint
    from electrolites.dlpno.local import LocalDLPNO
    from test_dlpno_gradient import STRESS, TIGHT, WATER, _displace

    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)

    class WithUnscaledT0(LocalDLPNO):
        def sort_triplets(self, total):
            self.unscaled = self.e_ijk.copy()
            super().sort_triplets(total)

    def ranks(state):
        # The two lone-pair triplets are mirror images at each displacement.
        # Roundoff can reverse their order at the 90% strong/weak boundary.
        # Match exactly this pair by its chosen scale, retaining each rank.
        assert state.trip[-2:] == [(2, 2, 3), (2, 3, 3)]
        assert np.ptp(state.unscaled[-2:]) < 1e-14
        assert np.count_nonzero(state.strong_trip[-2:]) == 1
        shapes = [(s, x.shape) for s, x in zip(state.tno_scale, state.X_tno)]
        return [x.shape for x in state.X], shapes[:-2], sorted(shapes[-2:])

    def solve(dz):
        mf = scf.RHF(_displace(mol, dz))
        mf.conv_tol, mf.conv_tol_grad = 1.e-13, 1.e-10
        mf.kernel()
        assert mf.converged
        parent = WithUnscaledT0(mf, triples='t1', verbose=0, T_CUT_TRIPLES_WEAK=2.e-5,
                                **STRESS, **TIGHT)
        parent.kernel()
        return parent

    center = solve(0.)
    assert abs(center.e['t_screened']) > 1.e-5
    source, calls = triples_adjoint.triplet_source, []

    def traced(view, t, *args, **kwargs):
        calls.append((id(view), view.trip[t]))
        return source(view, t, *args, **kwargs)

    monkeypatch.setattr(triples_adjoint, 'triplet_source', traced)
    for mode in ('0', '1'):
        monkeypatch.setenv('DLPNO_SPLIT_T0_SCREEN', mode)
        calls.clear()
        g = center.nuc_grad_method(checkpoint_pnos=True).kernel()
        preliminary = [trip for key, trip in calls if key == calls[0][0]]
        n = len(set(preliminary))
        assert n > len(center.trip) > 0
        if mode == '0':
            assert len(preliminary) == 2*n
            ref = g
        else:
            assert sorted(preliminary[n:]) == sorted(set(preliminary[:n])-set(center.trip))
            np.testing.assert_allclose(g, ref, rtol=0., atol=2.e-10)
    h = 1.e-4
    plus, minus = solve(h), solve(-h)
    for other in (plus, minus):
        assert center.trip == other.trip
        np.testing.assert_array_equal(center.strong, other.strong)
        assert ranks(center) == ranks(other)
    assert abs(g[1, 2]-(plus.e['tot']-minus.e['tot'])/(2*h)) < 2.e-8
