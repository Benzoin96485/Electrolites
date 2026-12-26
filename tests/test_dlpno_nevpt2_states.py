"""Root-specific Dyall energies, mixed spin sectors and ORCA state masks."""

from copy import copy

import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf

from benchmarks import dlpno_nevpt2_states as bench
from electrolites import mrpt2_ref
from electrolites.dlpno_nevpt2 import (
    CoreOptions,
    canonical_ri_limit,
    canonical_ri_states,
    dlpno_nevpt2,
    dlpno_nevpt2_states,
)


FULL = dict(t_cut_do=0, t_cut_pno=0, t_cut_mkn=0)


@pytest.fixture(scope="module")
def mf():
    mol = gto.M(atom=bench.ATOMS["CH2"], basis="sto-3g", unit="Bohr", verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12)


def mixed(mf, *, optimize=False):
    mc = (mcscf.CASSCF if optimize else mcscf.CASCI)(mf, 2, 2)
    s = fci.direct_spin0.FCI(mf.mol)
    s.spin = 0
    s.nroots = 2
    t = fci.direct_spin1.FCI(mf.mol)
    t.spin = 2
    t.nroots = 1
    mc = mcscf.addons.state_average_mix_(mc, [s, t], [0.5, 0.25, 0.25])
    if optimize:
        mc.max_cycle_macro = 80
        mc.conv_tol = 1e-10
    mc.kernel()
    assert mc.converged
    return mc


def independent(mc, i, ne):
    ref = mrpt2_ref.Reference(mc.mol, mc.mo_coeff, mc.ci[i], mc.ncore, mc.ncas, ne)
    e, terms = mrpt2_ref.solve(
        *ref.build("dyall"), coupled=False, scaled=False, thresh=1e-6
    )
    return ref.energy_ref(), e, terms


@pytest.mark.parametrize("optimize", [False, True])
def test_mixed_spin_direct_determinants(mf, optimize):
    mc = mixed(mf, optimize=optimize)
    original = mc.mo_coeff.copy()
    ci = [x.copy() for x in mc.ci]
    result = dlpno_nevpt2_states(mc, **FULL)
    assert [
        (s.index, s.block, s.root, s.multiplicity, s.nelecas) for s in result.states
    ] == [(0, 0, 0, 1, (1, 1)), (1, 0, 1, 1, (1, 1)), (2, 1, 0, 3, (2, 0))]
    for i, row in enumerate(result.states):
        e0, e, terms = independent(mc, i, row.nelecas)
        assert abs(row.e_ref - e0) < 1e-9
        assert abs(row.e_corr - e) < 1e-9
        assert max(abs(row.e_class[k] - v) for k, v in terms.items()) < 1e-9
        assert row.result is None and row.inactive_root == i
        assert row.spin_removed < 1e-8 and row.ci_residual < 1e-7
        single = dlpno_nevpt2(mc, root=i, **FULL)
        assert abs(row.e_corr - single.e_corr) < 1e-11
    assert [s.weight for s in result.states] == [0.5, 0.25, 0.25]
    assert (
        abs(
            result.weighted_total
            - np.dot([0.5, 0.25, 0.25], [s.e_tot for s in result.states])
        )
        < 1e-12
    )
    assert np.array_equal(original, mc.mo_coeff)
    assert all(np.array_equal(x, y) for x, y in zip(ci, mc.ci))


def test_state_average_and_plain_casci(mf):
    for average in (False, True):
        mc = mcscf.CASCI(mf, 2, 2)
        mc.fcisolver = fci.direct_spin0.FCI(mf.mol)
        if average:
            mc = mc.state_average_([0.7, 0.3])
        else:
            mc.fcisolver.nroots = 2
        mc.kernel()
        r = dlpno_nevpt2_states(mc, roots=[1, 0], keep_results=True, **FULL)
        assert [s.index for s in r.states] == [1, 0]
        assert all(s.result is not None for s in r.states)
        assert [s.weight for s in r.states] == ([0.3, 0.7] if average else [None, None])
        assert (r.weighted_total is not None) == average
        assert abs(r.gap(0, 1) + r.gap(1, 0)) < 1e-13
        assert r.by_index(1).e_tot == r.states[0].e_tot
        with pytest.raises(KeyError):
            r.by_index(2)
        assert dlpno_nevpt2_states(mc, roots=[1], **FULL).weighted_total is None


def test_mixed_masks_cache_and_order(mf, monkeypatch):
    mc = mixed(mf)
    calls = []
    get = mc.get_h2eff

    def tracked(*args):
        calls.append(1)
        return get(*args)

    monkeypatch.setattr(mc, "get_h2eff", tracked)
    states = dlpno_nevpt2_states(
        mc,
        selected_roots={1: [0], 0: [1]},
        core=CoreOptions(),
        keep_results=True,
        inactive_basis="first",
        **FULL,
    )
    assert len(calls) == 1
    a, b = states.states
    assert (a.index, b.index) == (2, 1)
    assert a.inactive_root == b.inactive_root == 2
    assert states.weighted_total is None
    assert a.result.core_report == b.result.core_report
    assert np.array_equal(a.result.localized, b.result.localized)
    assert not np.shares_memory(a.result.localized, b.result.localized)
    assert a.result.e_ref != b.result.e_ref
    # Reusing the first root in the reversed order must create a fresh cache.
    again = dlpno_nevpt2_states(
        mc, roots=[1, 2], core=CoreOptions(), inactive_basis="first", **FULL
    )
    assert len(calls) == 2 and again.states[1].inactive_root == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(root=0),
        dict(roots=[]),
        dict(roots=[-1]),
        dict(roots=[1, 1]),
        dict(roots=[False]),
        dict(roots={1, 0}),
        dict(roots=[3]),
        dict(roots=0),
        dict(selected_roots=[]),
        dict(selected_roots={}),
        dict(selected_roots={0: []}),
        dict(selected_roots={0: [1, 1]}),
        dict(selected_roots={0: {1, 0}}),
        dict(selected_roots={1: [1]}),
        dict(selected_roots={2: [0]}),
        dict(roots=[0], selected_roots={0: [0]}),
        dict(keep_results=1),
        dict(return_spaces=True),
        dict(inactive_basis="average"),
    ],
)
def test_invalid_selection(mf, kwargs):
    with pytest.raises(ValueError):
        dlpno_nevpt2_states(mixed(mf), **kwargs)


def test_inconsistent_reference_rejected(mf):
    mc = mixed(mf)
    mc.converged = False
    with pytest.raises(ValueError, match="converged CASCI"):
        dlpno_nevpt2_states(mc, **FULL)
    mc.converged = True
    mc.fcisolver.converged = False
    with pytest.raises(ValueError, match="converged CAS solver"):
        dlpno_nevpt2_states(mc, **FULL)
    mc.fcisolver.converged = True
    mc.fcisolver.weights = [0.5, 0.25, -0.25]
    with pytest.raises(ValueError, match="normalized weight"):
        dlpno_nevpt2_states(mc, **FULL)
    mc.fcisolver.weights = [0.25, 0.5, 0.25]
    with pytest.raises(ValueError, match="weighted energy disagrees"):
        dlpno_nevpt2_states(mc, **FULL)
    mc.fcisolver.weights = [0.5, 0.25, 0.25]
    mc.fcisolver.e_states = list(mc.e_states)
    mc.fcisolver.e_states[0] += 1e-3
    with pytest.raises(ValueError, match="energy disagrees"):
        dlpno_nevpt2_states(mc, roots=[0], **FULL)
    mc.fcisolver.e_states[0] -= 1e-3
    mc.ci[1] = mc.ci[0].copy()
    with pytest.raises(ValueError, match="orthogonal"):
        dlpno_nevpt2_states(mc, **FULL)
    mc.fcisolver.fcisolvers[1].spin = 1
    with pytest.raises(ValueError, match="spin"):
        dlpno_nevpt2_states(mc, **FULL)


def test_contaminated_ci_rejected_before_projection(mf):
    mc = mixed(mf)
    triplet = np.array([[0, 1], [-1, 0]]) / np.sqrt(2)
    mc.ci[0] += triplet
    with np.errstate(divide="raise", invalid="raise"):
        with pytest.raises(ValueError, match="spin contamination"):
            dlpno_nevpt2_states(mc, roots=[0], **FULL)


@pytest.fixture(scope="module")
def data():
    return bench.origins.load(bench.DATA)


def test_archive_root_labels_and_mask_weight_sum(data):
    assert set(data) == set(dict(bench.cases()))
    count = 0
    for name, spec in bench.cases():
        case = data[name]
        assert all(case[k] == v for k, v in spec.items())
        for tag, control in case["results"].items():
            if "abort" in control:
                assert name == "CH2big" and tag == "Default"
                continue
            assert len(control["states"]) == len(case["selected"])
            weighted = 0.0
            for i, row in zip(case["selected"], control["states"]):
                m, r, w = case["indices"][i]
                assert (m, r) == (row["mult"], row["root"])
                assert abs(row["e0"] - case["energies"][i]) < 1e-10
                assert abs(row["e2"] - sum(row["terms"].values())) < 5e-12
                weighted += w * row["e"]
                count += 1
            assert abs(weighted - control["final"]) < 1e-9
            if tag == "Default":
                assert control["localizations"] == (1 if case["nfrozen"] else 2)
    assert count == 279


def test_selected_zero_weight_is_a_valid_energy(data):
    case = data["CH2zeropick"]
    for tag in ("FIC", "Default"):
        assert case["results"][tag]["final"] == 0
    mc = bench.reference(case)
    r = canonical_ri_states(mc, roots=[1], core=CoreOptions())
    assert r.weighted_total is None
    assert r.states[0].weight == 0
    assert abs(r.states[0].e_tot - case["results"]["FIC"]["states"][0]["e"]) < 1e-9
    assert r.states[0].e_tot < -38.0


@pytest.mark.parametrize(
    "first,reverse",
    bench.MASK_PAIRS,
)
def test_reversing_a_root_mask(data, first, reverse):
    a, b = data[first], data[reverse]
    assert a["selected"] == b["selected"][::-1]
    mc = bench.reference(a)
    opts = dict(core=CoreOptions(), preset="NormalPNO")
    independent_a = dlpno_nevpt2_states(mc, roots=a["selected"], **opts)
    independent_b = dlpno_nevpt2_states(mc, roots=b["selected"], **opts)
    for state in independent_a.states:
        assert abs(state.e_corr - independent_b.by_index(state.index).e_corr) < 1e-11
    common = []
    for case in (a, b):
        result = dlpno_nevpt2_states(
            mc, roots=case["selected"], inactive_basis="first", **opts
        )
        for row, ref in zip(result.states, case["results"]["Default"]["states"]):
            assert abs(row.e_corr - ref["e2"]) < 1e-9
        common.append(result)
    assert (
        max(
            abs(z.e_corr - common[1].by_index(z.index).e_corr) for z in common[0].states
        )
        > 1e-7
    )


@pytest.mark.parametrize("first,reverse", bench.MASK_PAIRS)
def test_frozen_span_and_all_electron_controls(data, first, reverse):
    masks = [data[first]["selected"], data[reverse]["selected"]]
    mc = bench.reference(data[first])
    for policy, changed in [
        (dict(core=CoreOptions()), True),
        (dict(nfrozen=data[first]["nfrozen"]), False),
        (dict(core=CoreOptions(freeze=False)), False),
    ]:
        a, b = [
            dlpno_nevpt2_states(mc, roots=r, inactive_basis="first", **policy, **FULL)
            for r in masks
        ]
        largest = max(abs(s.e_corr - b.by_index(s.index).e_corr) for s in a.states)
        if changed:
            assert largest > 1e-7
        else:
            assert largest < 1e-10
    for name, roots in zip((first, reverse), masks):
        case = data[name + "all"]
        r = dlpno_nevpt2_states(
            mc,
            roots=roots,
            inactive_basis="first",
            core=CoreOptions(freeze=False),
            preset="NormalPNO",
        )
        for row, target in zip(r.states, case["results"]["Default"]["states"]):
            if name + "all" in bench.E_CONTROLS and row.root == 0:
                assert -4e-6 < row.e_corr - target["e2"] < -3.5e-6
            else:
                assert abs(row.e_corr - target["e2"]) < 1e-9


@pytest.mark.parametrize("name", bench.E_CONTROLS)
def test_multipole_control_moves_different_states_in_opposite_directions(data, name):
    case = data[name]
    mc = bench.reference(case)
    controls = case["results"]["Default"]
    changed = dlpno_nevpt2_states(
        mc,
        roots=case["selected"],
        inactive_basis="first",
        core=CoreOptions(freeze=False),
        preset="NormalPNO",
        t_cut_multipole=2e-6,
        keep_results=True,
    )
    for row, ref, (count, tail) in zip(
        changed.states, controls["states"], controls["e_skipped"]
    ):
        skipped = row.result.multipole_skipped["E"]
        assert count == len(skipped)
        assert abs(sum(skipped.values()) - tail) < 2e-12
        if row.root == 0:
            assert abs(row.e_corr - ref["e2"]) < 1e-9
        else:
            assert abs(row.e_class["B"] - ref["terms"]["B"]) > 9e-7


def test_density_screening_does_not_change_occupied_space(data):
    a, b = data["H2CO6"], data["H2CO6ps"]
    assert b["parent_span_error"] < 1e-8
    mc = bench.reference(b)
    root = 3
    fic = canonical_ri_limit(mc, root=root, core=CoreOptions())
    assert abs(fic.e_corr - b["results"]["FIC"]["states"][root]["e2"]) < 1e-9
    assert abs(fic.e_corr - a["results"]["FIC"]["states"][root]["e2"]) > 5e-7


@pytest.mark.parametrize("tag", ["FIC", "Default"])
def test_isolated_high_rank_density_cutoffs(data, tag):
    base, d3, d4, full = (
        data["H2CO6" + suffix]["results"][tag] for suffix in ("", "d3", "d4", "ps")
    )
    assert d3["D4"] == base["D4"] and d3["D3"] == []
    assert d4["D3"] == base["D3"] and d4["D4"] == []
    assert full["D3"] == full["D4"] == []
    e0, e3, e4, e34 = (x["states"][3]["e2"] for x in (base, d3, d4, full))
    assert abs(e3 - e34) > 7e-7
    assert abs(e4 - e34) < 1e-9
    assert abs(e3 - e0) > 2e-8


def test_nonaveraged_reference_identity(mf):
    mc = mcscf.CASCI(mf, 2, 2)
    mc.fcisolver = fci.direct_spin0.FCI(mf.mol)
    mc.fcisolver.nroots = 2
    mc.kernel()
    broken = copy(mc)
    broken.e_tot = [float(mc.e_tot[0])]
    with pytest.raises(ValueError, match="per CAS root"):
        dlpno_nevpt2_states(broken, **FULL)
