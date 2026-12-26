"""Automatic core assignments, correlated semicore controls and ECP references."""

from copy import copy

import numpy as np
import pytest
from pyscf import gto, mcscf, scf

from benchmarks import dlpno_nevpt2_core as bench
from benchmarks import dlpno_nevpt2_metals as metals
from electrolites import mrpt2_ref
from electrolites._nevpt2_core import partition_core
from electrolites.dlpno_nevpt2 import (
    CoreOptions,
    atomic_cores,
    canonical_ri_limit,
    dlpno_nevpt2,
)


FULL = dict(t_cut_pno=0, t_cut_do=0, t_cut_mkn=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(freeze=-1),
        dict(freeze=2.0),
        dict(semicore="auto"),
        dict(core_electrons=(3,)),
        dict(core_electrons=(False,)),
        dict(core_electrons=(-2,)),
        dict(core_electrons=[None]),
        dict(min_weight=0),
        dict(min_weight=np.inf),
        dict(min_weight=1.1),
        dict(min_gap=np.nan),
        dict(min_gap=True),
        dict(min_gap=-2.0),
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        CoreOptions(**kwargs)


def test_ghost_ecp_and_per_atom_counts():
    mol = gto.M(
        atom="I 0 0 0; Rb 0 0 5; ghost-C 0 5 0",
        basis="def2-svp",
        ecp={"I": "def2-svp", "Rb": "def2-svp"},
        verbose=0,
    )
    default = atomic_cores(mol)
    assert [
        (a.nuclear_charge, a.ecp_electrons, a.core_electrons, a.deep) for a in default
    ] == [(53, 28, 36, 4), (37, 28, 18, 0), (0, 0, 0, 0)]
    custom = atomic_cores(mol, CoreOptions(core_electrons=(28, 36, None)))
    assert [a.deep for a in custom] == [0, 4, 0]
    for values in [(None,), (54, None, None), (None, None, 2)]:
        with pytest.raises(ValueError):
            atomic_cores(mol, CoreOptions(core_electrons=values))
    with pytest.raises(TypeError, match="CoreOptions"):
        atomic_cores(mol, True)


def test_chemical_table():
    # A real one-function molecule per element covers even the table breaks
    # where no standard Gaussian basis is available in PySCF.
    from pyscf.data import elements

    rows = [
        (4, 0),
        (12, 2),
        (30, 10),
        (38, 18),
        (48, 28),
        (70, 36),
        (80, 46),
        (103, 68),
        (118, 100),
    ]
    lo = 1
    for hi, electrons in rows:
        for z in range(lo, hi + 1):
            mol = gto.M(
                atom=[(elements.ELEMENTS[z], (0, 0, 0))],
                spin=z % 2,
                basis={"default": [[0, [1.0, 1.0]]]},
                verbose=0,
            )
            (atom,) = atomic_cores(mol)
            assert atom.core_electrons == electrons
            assert atom.deep == electrons // 2
            assert atom.semicore == (4 if 21 <= z <= 30 else 0)
        lo = hi + 1


def test_locality_repair_and_ambiguous_crossing():
    mol = gto.M(atom=bench.CH2, basis="sto-3g", unit="Bohr", verbose=0)
    s = np.eye(mol.nao)
    # Synthetic orthogonal orbitals, with a ligand MO below C 1s.
    inactive = s[:, [-2, 0, 1]]
    active = s[:, [2]]
    f = np.diag(np.array([-4.0, -2.0, 0.2, 0.3, 0.4, -4.5, 0.1]))
    c, r = partition_core(mol, inactive, active, f, s, CoreOptions())
    assert (
        r.reordered
        and r.order == (1, 0, 2)
        and r.deep == (1,)
        and r.deep_weights == (1.0, None, None)
    )
    np.testing.assert_allclose(abs(c[:, 0]), s[:, 0])
    f[0, 0] = -4.5 + 1e-8
    with pytest.raises(ValueError, match="degenerate"):
        partition_core(mol, inactive, active, f, s, CoreOptions())
    with pytest.raises(ValueError, match="ambiguous"):
        partition_core(mol, s[:, [-2, -1]], active, f, s, CoreOptions())
    with pytest.raises(ValueError, match="active energy"):
        partition_core(mol, s[:, [0, 1]], s[:, [-2]], f, s, CoreOptions())
    with pytest.raises(ValueError, match="exceeds"):
        partition_core(mol, s[:, :0], active, f, s, CoreOptions())


def test_exact_degeneracy_inside_selected_block():
    mol = gto.M(atom="C 0 0 0; C 0 0 4", basis="sto-3g", verbose=0)
    s = np.eye(mol.nao)
    f = -np.eye(mol.nao)
    f[0, 0] = f[5, 5] = -10
    c = s[:, [0, 5, 1, 6]]
    u = np.linalg.qr(np.random.default_rng(741).normal(size=(4, 4)))[0]
    a, r = partition_core(mol, c, s[:, [3]], f, s, CoreOptions())
    b, t = partition_core(mol, c @ u, s[:, [3]], f, s, CoreOptions())
    assert r.nfrozen == t.nfrozen == 2
    np.testing.assert_allclose(a, b, atol=2e-13)
    with pytest.raises(ValueError, match="degenerate"):
        partition_core(mol, c, s[:, [3]], f, s, CoreOptions(freeze=1))


@pytest.fixture(scope="module")
def water():
    mol = gto.M(atom="O 0 0 0; H 0 .76 -.5; H .02 -.8 -.45", basis="sto-3g", verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(conv_tol=1e-12), 2, 2)
    mc.kernel()
    return mc


@pytest.mark.parametrize("freeze", [True, False])
def test_occupied_rotation_and_independent_determinants(water, freeze):
    mc = copy(water)
    n = mc.ncore
    rng = np.random.default_rng(873)
    mc.mo_coeff = water.mo_coeff.copy()
    mc.mo_coeff[:, :n] = (
        water.mo_coeff[:, :n] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    )
    before = mc.mo_coeff.copy()
    result = dlpno_nevpt2(mc, core=CoreOptions(freeze=freeze), **FULL)
    assert result.core_report.nfrozen == int(freeze)
    assert result.core_report.correlated_core == int(not freeze)
    assert np.array_equal(before, mc.mo_coeff)
    # Independent PySCF Fock construction and the determinant-space
    # Dyall Hamiltonian test both occupied partition and active equations.
    mo = water.mo_coeff.copy()
    c = mo[:, :n]
    mo[:, :n] = c @ np.linalg.eigh(c.T @ water.get_fock() @ c)[1]
    ref = mrpt2_ref.Reference(
        mc.mol, mo, mc.ci, n - int(freeze), 2, mc.nelecas, nfrozen=int(freeze)
    )
    e, terms = mrpt2_ref.solve(
        *ref.build("dyall"), coupled=False, scaled=False, thresh=1e-6
    )
    assert abs(result.e_corr - e) < 1e-10
    assert max(abs(result.e_class[k] - v) for k, v in terms.items()) < 1e-10


def test_automatic_is_opt_in(water):
    assert dlpno_nevpt2(water, **FULL).core_report is None
    with pytest.raises(TypeError, match="CoreOptions"):
        dlpno_nevpt2(water, core=True)
    for opt in (dict(nfrozen=1), dict(correlated_core=1)):
        with pytest.raises(ValueError, match="mutually exclusive"):
            dlpno_nevpt2(water, core=CoreOptions(), **opt)
    for opt in (CoreOptions(freeze=2), CoreOptions(freeze=False, semicore="frozen")):
        with pytest.raises(ValueError, match="freeze|frozen"):
            dlpno_nevpt2(water, core=opt)


@pytest.fixture(scope="module")
def data():
    return bench.origins.load(bench.DATA)


def test_archive_counts(data):
    assert set(data) == set(dict(bench.cases()))
    for name, spec in bench.cases():
        case = data[name]
        assert all(case[k] == v for k, v in spec.items())
        atom = atomic_cores(bench.archive._molecule(spec))
        assert sum(a.deep for a in atom) == spec["nfrozen"] + spec["correlated_core"]
        assert case["results"]["Default"]["span_error"] < 1e-8
        assert case["results"]["Default"]["settings"] == bench.archive.water.printed(
            "Default"
        )
        assert case.get("unfreeze_span_error", 0) < 1e-8


@pytest.mark.parametrize("name", ["I", "Rb-all", "Ba", "Au", "Zn-all"])
def test_ri_ecp_and_chemical_core(data, name):
    case = data[name]
    mc = bench.archive.reference(case)
    core = CoreOptions(freeze=bool(case["nfrozen"]))
    ref = canonical_ri_limit(mc, core=core)
    assert ref.core_report.nfrozen == case["nfrozen"]
    assert ref.core_report.correlated_core == case["correlated_core"]
    assert abs(ref.e_corr - case["results"]["FIC"]["e2"]) < 2e-9
    full = dlpno_nevpt2(mc, core=core, **FULL)
    assert max(abs(full.e_class[k] - v) for k, v in ref.e_class.items()) < 2e-9
    with pytest.raises(ValueError, match="mutually exclusive"):
        canonical_ri_limit(mc, core=core, nfrozen=1)


def test_semicore_blocks_and_rotated_input():
    case = metals.origins.load(metals.DATA)["FeH2"]
    mc = metals.archive.reference(case)
    orig = dlpno_nevpt2(mc, preset="NormalPNO", core=CoreOptions())
    assert abs(orig.e_corr - case["results"]["Default"]["e2"]) < 1e-9
    rng = np.random.default_rng(338)
    n = mc.ncore
    mc.mo_coeff[:, :n] = mc.mo_coeff[:, :n] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    auto = dlpno_nevpt2(mc, preset="NormalPNO", core=CoreOptions())
    assert abs(orig.e_corr - auto.e_corr) < 1e-9
    semi = dlpno_nevpt2(mc, preset="NormalPNO", core=CoreOptions(semicore="correlated"))
    assert semi.core_report.semicore == tuple(range(5, 9))
    assert semi.core_report.correlated_core == 4
    assert abs(1e6 * (semi.e_corr - auto.e_corr) + 18.36729) < 2e-4
    frozen = canonical_ri_limit(mc, core=CoreOptions(semicore="frozen"))
    custom = canonical_ri_limit(mc, core=CoreOptions(core_electrons=(18, None, None)))
    assert frozen.core_report.nfrozen == 9
    assert abs(frozen.e_corr - custom.e_corr) < 1e-11


@pytest.mark.parametrize("symbol", ["I", "Zn", "Br", "Kr"])
def test_atom_order_controls(data, symbol):
    other = symbol + "-swap"
    assert data[other]["permutation_span_error"] < 2e-9
    for suffix in ("", "-all"):
        a = data[symbol + suffix]["results"]
        b = data[other + suffix]["results"]
        for tag in ("FIC", "Default"):
            assert abs(a[tag]["e2"] - b[tag]["e2"]) < 2e-10
    a = data[symbol]["results"]
    b = data[other]["results"]
    for n in bench.PARTIAL[other]:
        key = f"FIC_partial{n}"
        assert abs(a[key]["e2"] - b[key]["e2"]) < 1e-11
        for key in (f"Default_partial{n}", f"Default_limit{n}"):
            assert abs(a[key]["e2"] - b[key]["e2"]) > 1e-3
            assert a[key]["core_order"][0] == "C"
            assert b[key]["core_order"][-1] == "C"


def test_zinc_projection_swap_and_partial_freeze(data):
    case = data["Zn"]
    mc = bench.archive.reference(case)
    policy = CoreOptions(core_electrons=(None, None, None, 2))
    result = canonical_ri_limit(mc, core=policy)
    assert result.core_report.reordered and result.core_report.deep == (0, 5)
    assert abs(result.e_corr - case["results"]["FIC_chem2"]["e2"]) < 1e-9
    # A blind cut in the energy-sorted space has selected Zn 2s instead of C 1s.
    wrong = canonical_ri_limit(mc, nfrozen=2)
    assert abs(wrong.e_corr - result.e_corr) > 1e-3
    partial = canonical_ri_limit(mc, core=CoreOptions(freeze=5))
    assert partial.core_report.correlated_core == 1
    assert abs(partial.e_corr - case["results"]["FIC_partial10"]["e2"]) < 1e-9
    for name in ("Zn", "Zn-swap"):
        local = dlpno_nevpt2(
            bench.archive.reference(data[name]),
            core=CoreOptions(freeze=5),
            preset="NormalPNO",
        )
        assert abs(local.e_corr + 0.4044849066361) < 2e-9
        assert len(local.boys_reports) == 1 and local.boys_reports[0].first == 1


def test_multistart_bounds_and_no_input_mutation():
    from electrolites._nevpt2_boys import MAX_NEWTON, localize_block

    rng = np.random.default_rng(1172)
    x = rng.normal(size=(3, 5, 5))
    x += x.transpose(0, 2, 1)
    before = x.copy()
    coords = rng.normal(size=(6, 3))
    u, report = localize_block(x, 2, "multistart", coordinates=coords)
    assert report.mode == "multistart" and report.first == 2
    assert len(report.objectives) == 15
    score = report.objectives[report.winner]
    assert max(v for v in report.objectives if v is not None) - score < 1e-10
    assert report.largest_curvature < 1e-9 and report.gradient < 1e-9
    assert np.array_equal(x, before)
    np.testing.assert_allclose(u.T @ u, np.eye(5), atol=1e-12)
    with pytest.raises(ValueError, match="coordinates"):
        localize_block(x, 0, "multistart")
    with pytest.raises(ValueError, match="limited"):
        localize_block(
            np.zeros((3, MAX_NEWTON + 1, MAX_NEWTON + 1)),
            0,
            "multistart",
            coordinates=coords,
        )


def test_multiple_start_orbital_partition(data):
    # Independent Molden exports at the two atom orders. Compare reconstructed
    # localized subspaces as well as the energy under a partial freeze.
    rows = []
    for name in ("Br", "Br-swap"):
        mc = bench.archive.reference(data[name])
        result = dlpno_nevpt2(
            mc, core=CoreOptions(freeze=5), preset="NormalPNO", boys_mode="multistart"
        )
        assert [(r.first, r.size) for r in result.boys_reports] == [(0, 5), (5, 11)]
        rows.append((result, mc.mol))
    (a, m), (b, n) = rows
    nx = n.aoslice_by_atom()[0, 3]
    overlap = (
        a.localized.T
        @ m.intor_symmetric("int1e_ovlp")
        @ np.roll(b.localized, -nx, axis=0)
    )
    for block in (slice(None, 5), slice(5, None)):
        np.testing.assert_allclose(
            np.linalg.svd(overlap[block, block], compute_uv=False), 1, atol=2e-9, rtol=0
        )
    assert abs(a.e_corr - b.e_corr) < 1e-8
