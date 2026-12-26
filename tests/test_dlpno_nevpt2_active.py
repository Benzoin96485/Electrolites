"""Independent spin-free operator products and ORCA 7 preset controls."""

from dataclasses import replace
import json

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_presets as archive
from electrolites._nevpt2_active import active_plan, host_strings
from electrolites._nevpt2_pairs import Channels
from electrolites.dlpno_nevpt2 import dlpno_nevpt2


def _excitation_matrices(n, ne):
    # Explicit annihilation then creation on alpha-major, beta-minor bit
    # patterns. This check uses neither PySCF link tables nor FullSpace.
    alpha, beta = ([x for x in range(1 << n) if x.bit_count() == k] for k in ne)
    strings = [a + (b << n) for a in alpha for b in beta]
    pos = {s: i for i, s in enumerate(strings)}
    e = np.zeros((n, n, len(strings), len(strings)))
    for j, start in enumerate(strings):
        for shift in (0, n):
            for q in range(n):
                b = 1 << (q + shift)
                if not start & b:
                    continue
                middle = start ^ b
                sign = (middle & (b - 1)).bit_count()
                for p in range(n):
                    a = 1 << (p + shift)
                    if not middle & a:
                        e[p, q, pos[middle | a], j] += (-1) ** (
                            sign + (middle & (a - 1)).bit_count()
                        )
    return e


@pytest.mark.parametrize("ne", [(2, 2), (2, 1), (3, 0)])
def test_direct_operator_products(ne):
    n = 3
    E = _excitation_matrices(n, ne)
    rng = np.random.default_rng(20261226)
    c = rng.normal(size=E.shape[-1])
    c /= np.linalg.norm(c)
    h = rng.normal(size=(n, n))
    h = h + h.T
    b = rng.normal(size=(n, n, 5))
    b += b.transpose(1, 0, 2)
    g = np.einsum("pqa,rsa->pqrs", b, b)
    # Intentionally use a non-eigenstate, so H cannot be replaced by <H>.
    H = np.einsum("pq,pqij->ij", h, E)
    H += 0.5 * np.einsum("pqrs,pqij,rsjk->ik", g, E, E)
    H -= 0.5 * np.einsum("pqqs,psij->ij", g, E)
    Y = np.einsum("wzfy,xyij,wzjk->fxik", g, E, E)
    kinds = {"E": E, "H": H, "Y": Y}
    plan = active_plan(n, ne, 1, "cpu")
    full = host_strings(c, h, g, n, ne, plan)
    blocked = host_strings(c, h, g, n, ne, replace(plan, ket_columns=n, bra_columns=4))
    assert set(full) == {
        tuple(k) for k in ("E", "H", "HE", "EE", "EHE", "HEE", "EEE", "EHEE", "EEY")
    }
    for key in full:
        # Preserve each operator's two free orbital labels. Contract only
        # the determinant index between consecutive operators.
        value = c
        for operator in key:
            value = np.tensordot(value, kinds[operator], axes=(-1, -2))
        expected = value @ c
        np.testing.assert_allclose(full[key], expected, rtol=1e-13, atol=1e-11)
        np.testing.assert_allclose(blocked[key], expected, rtol=1e-13, atol=1e-11)


def test_memory_plan():
    plan = active_plan(10, (5, 5), 224, "cpu")
    assert plan.determinants == 63504
    assert 0 < plan.bra_columns < 100
    assert plan.ket_columns % 10 == 0 and 0 < plan.ket_columns < 100
    assert plan.workspace_bytes < plan.string_bytes <= 224_000_000
    assert 0 < plan.projection_bytes <= 224_000_000
    for memory in (np.inf, np.nan, -1, 0):
        with pytest.raises(ValueError, match="max_memory"):
            active_plan(10, (5, 5), memory, "cpu")
    with pytest.raises(MemoryError, match="active projection"):
        active_plan(10, (5, 5), 100, "cpu")
    with pytest.raises(MemoryError, match="active strings"):
        active_plan(12, (6, 6), 500, "cpu")
    with pytest.raises(ValueError, match="determinant"):
        active_plan(6, (3, 7), 100, "cpu")


def test_exchange_degeneracy():
    # The two exchange sectors use unrelated bases in a degenerate
    # subspace. A sign choice or column permutation cannot pair them.
    p = np.array([[0.2, 0.1, 0.0], [0.05, -0.1, 0.15]])
    q = np.sqrt(3) * np.array([[0.6, 0.8], [-0.8, 0.6]]) @ p
    projection = np.vstack([np.hstack([p, p]), np.hstack([q, -q])])
    parity = np.array([1, 1, -1, -1])
    modes = Channels(np.ones(4), projection, parity, 1, 2)
    assert len(list(modes.by_energy())) == 1
    groups = list(modes.by_energy(split=True))
    assert len(groups) == 2
    for group in groups:
        np.testing.assert_allclose(
            group.project[1, :3], np.sqrt(3) * group.project[0, :3], atol=1e-13
        )
    aligned = np.vstack([g.project for g in groups])
    np.testing.assert_allclose(
        aligned.T @ aligned, projection.T @ projection, atol=1e-13
    )
    weak = Channels(np.ones(2), projection[2:], parity[2:], 1, 2)
    assert len(list(weak.by_energy(split=True))) == 2
    ambiguous = Channels(np.ones(3), projection[1:], parity[1:], 1, 2)
    with pytest.raises(ValueError, match="matching exchange"):
        list(ambiguous.by_energy(split=True))


def test_ps_control(records):
    label = "N2-8-He"
    ordinary, full = records[label], records[label + "-ps"]
    assert ordinary["ci"]["truncation"]["D4"] == [1107, 198]
    assert not full["ci"]["truncation"]
    assert abs(ordinary["e0"] - full["e0"]) < 1e-10
    assert np.allclose(
        np.abs(ordinary["occupied"]), np.abs(full["occupied"]), rtol=0, atol=1e-8
    )
    # The prescreen contribution is common to both ORCA correlation energies.
    shift = [
        full["results"][tag]["e2"] - ordinary["results"][tag]["e2"]
        for tag in ("FIC", "Default")
    ]
    assert 2.1e-7 < shift[0] < 2.2e-7
    assert abs(shift[1] - shift[0]) < 1e-10
    assert abs(_run(full, "Default").e_corr - full["results"]["Default"]["e2"]) < 2e-9


@pytest.fixture(scope="module")
def records():
    return json.loads(archive.DATA.read_text())


def _run(record, tag, **updates):
    return dlpno_nevpt2(
        archive.reference(record), **(archive.options(record, tag) | updates)
    )


def test_preset_controls(records):
    record = records["CH2-all"]
    mc = archive.reference(record)
    for tag in ("LoosePNO", "NormalPNO", "TightPNO"):
        row = record["results"][tag]
        explicit = dlpno_nevpt2(
            mc,
            correlated_core=1,
            auxbasis=archive.base.AUX,
            extend_diagonal=True,
            pao_tol=1e-8,
            g_domains="root",
            t_cut_multipole=1e-6,
            t_cut_doij=1e-5,
            **row["settings"],
        )
        named = dlpno_nevpt2(mc, **archive.options(record, tag))
        assert named.preset == tag and named.g_domains == "root"
        assert abs(named.e_corr - explicit.e_corr) < 1e-12
        assert abs(named.e_corr - row["e2"]) < 2e-9
    a = dlpno_nevpt2(
        mc,
        preset="TightPNO",
        t_cut_pno=0,
        t_cut_do=0,
        t_cut_mkn=0,
        t_cut_fock=0,
        t_cut_multipole=0,
        t_cut_doij=0,
        extend_diagonal=False,
        g_domains="energy",
        pao_tol=1e-9,
    )
    b = dlpno_nevpt2(mc, t_cut_pno=0, t_cut_do=0, t_cut_mkn=0)
    assert abs(a.e_corr - b.e_corr) < 1e-12
    for kw in (
        dict(preset="unknown"),
        dict(g_domains="other"),
        dict(correlated_core=5),
        dict(correlated_core=2, nfrozen=2),
        dict(correlated_core=-1),
        dict(t_cut_pno_core=-1),
    ):
        with pytest.raises(ValueError):
            dlpno_nevpt2(mc, **kw)


def test_degenerate_removal_roots(records):
    record = records["N2-6"]
    grouped = _run(record, "LoosePNO", g_domains="energy")
    separate = _run(record, "LoosePNO")
    target = record["results"]["LoosePNO"]["terms"]["G"]
    assert len(grouped.g_shifts) == 4 and len(separate.g_shifts) == 6
    assert abs(grouped.e_class["G"] - target) > 3e-7
    assert abs(separate.e_class["G"] - target) < 2e-9


def test_core_pairs(records):
    record = records["N2-8-all"]
    target = record["results"]["Default"]["e2"]
    default = _run(record, "Default")
    full_cut = _run(record, "Default", t_cut_pno_core=1.0)
    mixed = _run(record, "Default", correlated_core=0)
    assert abs(default.e_corr - target) < 2e-9
    assert abs(full_cut.e_corr - target) > 2e-7
    assert abs(mixed.e_corr - target) > 2e-5
    # The core factor applies to inactive H/E/D pair occupations.
    assert abs(default.e_class["G"] - full_cut.e_class["G"]) < 1e-12


def test_only_one_inactive(records):
    for label in archive.ONE_INACTIVE:
        record = records[label]
        assert record["results"]["Default"]["error"] == archive.ERROR
    record = records["H4-2"]
    assert np.isfinite(_run(record, "Default").e_corr)
    assert abs(_run(record, "FIC").e_corr - record["results"]["FIC"]["e2"]) < 1e-9
    control = records["H6-2"]
    assert (
        abs(_run(control, "Default").e_corr - control["results"]["Default"]["e2"])
        < 1e-9
    )
