"""Independent checks of the direct rank-four traces and selected CI space."""

from dataclasses import replace
import json

import numpy as np
import pytest
from pyscf import fci

from benchmarks import mr_eom as base, mr_eom_traces as replay
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra, _Rank
from electrolites._mr_eom_traces import TracedAlgebra
from electrolites.mrci import _spin_square


@pytest.mark.parametrize("n,no", [(2, 2), (4, 3), (5, 4), (6, 3)])
def test_random_rank_four_contractions(n, no):
    # Nonsymmetric scalar operators exercise both orientations of every
    # antisymmetrized diagram independently of the excitation masks.
    rng = np.random.default_rng(91)
    ci = rng.normal(size=(no, no))
    ci /= np.linalg.norm(ci)
    dm1, dm2 = fci.direct_spin1.make_rdm12(ci, no, (1, 1))
    dm1 = np.pad(dm1, ((0, n - no),) * 2)
    dm2 = np.pad(dm2.transpose(0, 2, 1, 3), ((0, n - no),) * 4)
    a = Algebra(n, dm1, dm2)
    b = TracedAlgebra(n, dm1, dm2, no)
    assert len(b.rank) == 4

    def random_op():
        w = rng.normal(size=(n,) * 4)
        w = 0.5 * (w + w.transpose(1, 0, 3, 2))
        return [np.ones(1), a.one(rng.normal(size=(n, n))), a.two(w)]

    h, y = random_op(), random_op()
    hs, ys = a.sectors(h), a.sectors(y)
    c = a.vacuum(a._product(hs, ys, True))
    d = a.vacuum(a._product(a.sectors(c), ys, True))
    square = a.vacuum(a._product(ys, ys, False))
    for x, traces in (
        (d[4], b._commutator(c[3], y[2])),
        (square[4], b._trace(y[2], y[2], 2)),
    ):
        actual = [np.zeros(a.rank[k].size) for k in range(3)]
        b._add_low(actual, traces)
        expected = a.normal([np.zeros(a.rank[k].size) for k in range(4)] + [x])
        for i, j in zip(actual, expected, strict=True):
            np.testing.assert_allclose(i, j, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        b._square_three(y[2]), a.contract[3, 4] @ square[4], rtol=0, atol=1e-12
    )
    for normal_exp in (False, True):
        expected = a.transformed(hs, y, normal_exp)
        actual = b.transformed(hs[:4], y, normal_exp)
        for i, j in zip(actual, expected, strict=True):
            np.testing.assert_allclose(i, j, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "system,ccpt", [("H4", False), ("H5", True), ("H6-SA", False), ("H7", True)]
)
def test_both_algebras(system, ccpt):
    table = json.loads(base.DATA.read_text())
    mc = base.reference(system, table["systems"][system])
    opts = dict(roots=base.roots(system), level="U", ccpt=ccpt, tol=1e-10)
    a = mr_eom.kernel(mc, algebra="explicit", **opts)
    b = mr_eom.kernel(mc, algebra="traced", **opts)
    assert (a.algebra, b.algebra) == ("explicit", "traced")
    for x, y in zip(a.steps, b.steps, strict=True):
        assert x.name == y.name and x.omitted_pairs == y.omitted_pairs
        for field in ("energy", "one", "two", "residual"):
            np.testing.assert_allclose(
                getattr(x, field), getattr(y, field), atol=1e-10, rtol=0
            )
    for field in ("e_tot", "constant", "h1", "eri"):
        np.testing.assert_allclose(
            getattr(a, field), getattr(b, field), atol=1e-10, rtol=0
        )


@pytest.mark.parametrize("level", ["T", "SXD", "U"])
def test_selected_classes_and_spin(level):
    # Full alpha/beta Cartesian product as an independent small-system check.
    n, nc, no = 7, 2, 5
    for spin, _, det, masks, u, nref in mr_eom._spaces(
        n, nc, no, 7, {0.5: 1, 1.5: 1}, level, 4000
    ):
        na = int(3.5 + spin)
        ne = (na, 7 - na)
        a, b = (fci.cistring.make_strings(range(n), k) for k in ne)
        expected = []
        labels = []
        core = (1 << nc) - 1
        for alpha in a:
            for beta in b:
                h = (
                    2 * nc
                    - int(alpha & core).bit_count()
                    - int(beta & core).bit_count()
                )
                p = int(alpha >> no).bit_count() + int(beta >> no).bit_count()
                if (h, p) in mr_eom._CLASSES[level]:
                    expected.append(alpha | beta << n)
                    labels.append((h, p))
        np.testing.assert_array_equal(det, expected)
        for key, mask in masks.items():
            np.testing.assert_array_equal(mask, [label == key for label in labels])
        target = spin * (spin + 1)
        ss = _spin_square(det, n, ne).toarray()
        u = u.toarray()
        assert u.shape[1] == np.count_nonzero(
            abs(np.linalg.eigvalsh(ss) - target) < 1e-8
        )
        np.testing.assert_allclose(ss @ u, target * u, atol=1e-12, rtol=0)
        np.testing.assert_allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-12, rtol=0)
        assert not np.any(u[~masks[0, 0], :nref])
        assert not np.any(u[masks[0, 0], nref:])


def test_larger_frozen_case_and_sparse_properties(monkeypatch):
    rec = json.loads(replay.DATA.read_text())["systems"]["H2O"]
    mc = replay.reference("H2O", rec)
    run = rec["runs"]["T-CCPT"]
    r = mr_eom.kernel(mc, {0: 3, 1: 1}, level="T", ccpt=True, frozen=1)
    assert r.algebra == "traced" and len(r.h1) == 12
    np.testing.assert_array_equal(list(r.dimensions.values()), run["csfs"])
    np.testing.assert_allclose(r.e_tot, run["ci"], atol=1e-9, rtol=0)
    # Direct highest-weight checks use a complete PySCF FCI vector only
    # here. Production densities and SOC must work without such a vector.
    from electrolites._mr_eom_properties import _SelectedState

    bra, ket = (_SelectedState(r, i) for i in (0, 1))
    dense = fci.direct_spin1.trans_rdm1(bra.highest, ket.highest, 12, (4, 4)).T
    np.testing.assert_allclose(mr_eom.density(r, 0, 1), dense, atol=1e-13, rtol=0)
    with pytest.raises(MemoryError, match="spin components"):
        _SelectedState(replace(r, max_memory=1), 0).highest

    def no_full_ci(*args, **kwargs):
        raise AssertionError("unexpected full CI embedding")

    monkeypatch.setattr(fci.cistring, "make_strings", no_full_ci)
    p = mr_eom.properties(r)
    assert p.oscillator_strength[-1] == 0
    z = mr_eom.state_interaction(r)
    np.testing.assert_allclose(z.soc, z.soc.conj().T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        z.density, mr_eom.density(r, 0, ao=True), atol=1e-12, rtol=0
    )


def test_capacity_checks(monkeypatch):
    rec = json.loads(replay.DATA.read_text())["systems"]["H6"]
    mc = replay.reference("H6", rec)
    with pytest.raises(ValueError, match="algebra"):
        mr_eom.kernel(mc, {0: 1}, algebra="missing")
    with pytest.raises(ValueError, match="64-bit"):
        mr_eom._backend(32, "traced")

    def no_allocation(*args, **kwargs):
        raise AssertionError("expected preflight before tensor allocation")

    monkeypatch.setattr(mr_eom.ao2mo, "kernel", no_allocation)
    mc.max_memory = 20
    with pytest.raises(MemoryError, match="traced rank-four"):
        mr_eom.kernel(mc, {0: 1})
    monkeypatch.setattr(fci.cistring, "make_strings", no_allocation)
    with pytest.raises(MemoryError, match="CI array"):
        list(mr_eom._spaces(16, 1, 13, 14, {0: 1}, "T", 4000))


def test_sparse_high_bits_and_class_counts():
    r = _Rank(31, 2)
    code = (1 << 61) | (1 << 60)
    np.testing.assert_array_equal(r.modes[r.address[code]], [60, 61])
    assert r.address[code ^ 1] == -1
    # The complete product has binom(30,13)^2 slots. The selected singlet
    # sector needs 4 CAS, 48 one-hole and 64 one-particle determinants.
    _, _, det, masks, u, ref = next(mr_eom._spaces(30, 12, 14, 26, {0: 1}, "U", 4000))
    assert [int(mask.sum()) for mask in masks.values()] == [4, 48, 64]
    assert len(det) == 116 and u.shape[0] == 116 and ref == 3
    assert det.max() >= 1 << 59


def test_state_averaged_sxd_diagnostic():
    rec = json.loads(replay.DATA.read_text())["systems"]["H6-SA"]
    mc = replay.reference("H6-SA", rec)
    run = rec["runs"]["SXD-CC"]
    r = mr_eom.kernel(mc, {0: 3, 1: 1}, level="SXD", tol=1e-10)
    a, b = r.steps
    assert abs(a.energy - run["t_energy"]) < 1e-9
    assert abs(b.initial_doubles_norm2 - run["s_norm2"]) < 5.1e-10
    assert b.residual < 1e-10
    # The initial norm agrees. The first residual, converged amplitudes
    # and energies differ. Keep the discrepancy visible in the replay.
    assert abs(run["s_residual0"] - b.initial_residual) < 3.7e-4
    assert np.max(abs(r.e_tot - run["ci"])) < 5.2e-4
