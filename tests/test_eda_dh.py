"""Double-hybrid EDA against explicit RI-MP2 and field derivatives (J03)."""

from functools import lru_cache

import numpy as np
import pytest
from pyscf import df, dft, gto, scf

from electrolites import eda_nocv as eda
from electrolites import solvent_corr
from electrolites.dhdft import PARAMETERS

AUX = "def2-svp-ri"
B2 = PARAMETERS["B2PLYP"][0]
SYSTEMS = {
    # Both hydrogen molecules have non-contiguous AO ranges.
    "hh": ("H 0 0 0; H 2.3 .05 .2; H 0 0 .8; H 2.32 .72 .15", [[0, 2], [1, 3]], [0, 0]),
    "li2": ("Li 0 .05 0; Li 0 0 2.75", [[0], [1]], [-1, 1]),
    "nh2h2": (
        "N 0 0 0; H .1 .8 .63; H 0 -.85 .6; H 0 .15 2.85; H .74 .17 2.82",
        [[0, 1, 2], [3, 4]],
        [1, 0],
    ),
    "h3": ("H 0 0 0; H 0 0 .8; H 0 .2 2.7", [[0, 1], [2]], [0, 1]),
    "h6": (
        "H 0 0 0; H 0 0 .8; H 2.4 0 .2; H 2.4 0 .96; H 0 3 .1; H 0 2.9 .8",
        [[0, 1], [2, 3], [4, 5]],
        [0, 0, 0],
    ),
}


@lru_cache(None)
def reference(name, uhf=False, fit=False):
    atoms, _, spins = SYSTEMS[name]
    mol = gto.M(atom=atoms, spin=sum(spins), basis="6-31g", verbose=0)
    mf = (dft.UKS if mol.spin or uhf else dft.RKS)(mol, xc=B2)
    if fit:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 1
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=200)
    assert mf.converged
    return mf


def _independent(mf, nf, cos, css):
    """Contract unorthogonalized 3c integrals with the explicit Coulomb metric.

    Sum over all four ordered spin pairs, using a half weight for double
    counting. Build the occupied and virtual MP2 difference densities.
    """
    mol = mf.mol
    aux = df.addons.make_auxmol(mol, AUX)
    metric = aux.intor_symmetric("int2c2e")
    ints = df.incore.aux_e2(mol, aux, aosym="s1")
    c, e = mf.mo_coeff, mf.mo_energy
    if not mf.istype("UHF"):
        c, e = (c, c), (e, e)
    occ = [x[:, nf:n] for x, n in zip(c, mol.nelec)]
    vir = [x[:, n:] for x, n in zip(c, mol.nelec)]
    de = [eps[nf:n, None] - eps[None, n:] for eps, n in zip(e, mol.nelec)]
    b = [np.einsum("uvP,ui,va->iaP", ints, o, v, optimize=True) for o, v in zip(occ, vir)]
    d = np.zeros((2, mol.nao, mol.nao))
    energies = np.zeros(2)
    for s in range(2):
        y = np.linalg.solve(metric, b[s].reshape(-1, len(metric)).T).T.reshape(b[s].shape)
        for u in range(2):
            k = np.einsum("iaP,jbP->iajb", y, b[u], optimize=True)
            t = k / (de[s][:, :, None, None] + de[u])
            scaled = css * (t - t.transpose(0, 3, 2, 1)) if s == u else cos * t
            energies[int(s == u)] += 0.5 * np.vdot(k, scaled)
            oo = -np.einsum("iajb,kajb->ik", t, scaled)
            vv = np.einsum("iajb,icjb->ac", t, scaled)
            d[s] += occ[s] @ oo @ occ[s].T + vir[s] @ vv @ vir[s].T
    return energies, d


def _signed(d, res, i):
    f = res["fragments"][i]
    if f["spin"] < 0:
        d = d[::-1]
    if res["counterpoise"]:
        return d
    mol = res["mol"]
    aos = mol.aoslice_by_atom()
    idx = np.r_[tuple(slice(*aos[a, 2:]) for a in f["atoms"])]
    full = np.zeros((2, mol.nao, mol.nao))
    for spin in range(2):
        full[spin][np.ix_(idx, idx)] = d[spin]
    return full


def _closure(r):
    terms = (
        "electrostatic",
        "pauli",
        "orbital",
        "dispersion",
        "numerical",
        "solvent",
        "mp2",
    )
    assert abs(r["interaction"] - sum(r.get(k, 0.0) for k in terms)) < 2e-10
    assert abs(r["interaction"] - r["interaction_ks"] - r["mp2"]) < 2e-12
    assert abs(r["interaction_uncorrected"] + (r["bsse"] or 0.0) - r["interaction"]) < 2e-11
    assert abs((r["bsse"] or 0.0) - (r["bsse_ks"] or 0.0) - (r["mp2_bsse"] or 0.0)) < 2e-11
    assert abs(r["mp2"] - r["mp2_os"] - r["mp2_ss"]) < 2e-12
    assert abs(r["pair_residual"]) < 1e-8


@pytest.mark.parametrize(
    "name,cp,scales",
    [
        ("hh", False, (0.27, 0.27)),
        ("hh", True, (0.27, 0.27)),
        ("nh2h2", False, (0.51, 0.36)),
        ("nh2h2", True, (0.51, 0.36)),
        ("li2", False, (0.35, 0.0)),
        ("li2", True, (0.35, 0.0)),
        ("h3", False, (0.0, 0.44)),
        ("h6", True, (0.21, 0.15)),
    ],
)
def test_direct_mp2(name, cp, scales):
    mf = reference(name)
    _, frags, spins = SYSTEMS[name]
    r = eda.eda(
        mf,
        frags,
        spins=spins,
        counterpoise=cp,
        double_hybrid=scales,
        ri_auxbasis=AUX,
        frozen="auto",
        mp2_density="unrelaxed",
    )
    _closure(r)
    core = [1, 0] if name == "nh2h2" else [0] * len(frags)
    energy, d = _independent(mf, sum(core), *scales)
    total = mf.e_tot + sum(energy)
    raw = total
    assert abs(energy.sum() - r["mp2_adduct"]) < 2e-11
    for i, (f, nf) in enumerate(zip(r["fragments"], core)):
        ec, dm = _independent(f["mf"], nf, *scales)
        assert abs(f["mp2"] - ec.sum()) < 2e-11
        total -= f["mf"].e_tot + ec.sum()
        er = _independent(f["mf_own"], nf, *scales)[0] if cp else ec
        raw -= f["mf_own"].e_tot + er.sum()
        energy -= ec
        d -= _signed(dm, r, i)
    assert abs(total - r["interaction"]) < 2e-11
    assert abs(raw - r["interaction_uncorrected"]) < 2e-11
    np.testing.assert_allclose(energy, [r["mp2_os"], r["mp2_ss"]], atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(r["dm_mp2_correction"], d, atol=1e-11, rtol=0.0)
    assert abs(np.einsum("sij,ji->s", d, mf.get_ovlp())).max() < 1e-11
    for k, ch in enumerate(("alpha", "beta")):
        pure = eda.deformation_density(r, kind="mp2", channel=ch)
        pauli = eda.deformation_density(r, kind="pauli", channel=ch)
        orbital = eda.deformation_density(r, kind="orbital", channel=ch)
        orca = eda.deformation_density(r, kind="mp2_orca", channel=ch)
        full = eda.deformation_density(r, kind="double_hybrid", channel=ch)
        np.testing.assert_allclose(pure, d[k], atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(orca, pure + pauli, atol=1e-13)
        np.testing.assert_allclose(full, orca + orbital, atol=1e-13)


def _field(mf, spin=False):
    v = np.einsum("xij,x->ij", mf.mol.intor("int1e_r"), [0.41, -0.5, 0.76])
    return np.array([v, -v]) if spin else v


def _diff_mp2(mf, nf, scales, h, spin):
    perturbed = mf.copy()
    perturbed.chkfile = None
    if getattr(mf, "with_solvent", None) is not None:
        perturbed.with_solvent = mf.with_solvent.copy().reset(mf.mol)
    core = mf.get_hcore() + h * _field(mf, spin)
    perturbed.get_hcore = lambda *args: core
    if spin:
        # PySCF UKS accepts spin-specific Focks but its energy routine
        # assumes a spin-free one-electron Hamiltonian.
        def spin_energy(dm=None, h1e=None, vhf=None):
            if dm is None:
                dm = perturbed.make_rdm1()
            if vhf is None:
                vhf = perturbed.get_veff(perturbed.mol, dm)
            two = vhf.ecoul + vhf.exc
            return np.sum(core * dm) + two, two

        perturbed.energy_elec = spin_energy
    perturbed.kernel(dm0=mf.make_rdm1())
    assert perturbed.converged
    return _independent(perturbed, nf, *scales)[0].sum()


@pytest.mark.parametrize(
    "name,cp,fit,spin,pcm",
    [
        ("hh", False, False, False, False),
        ("hh", True, False, False, True),
        ("nh2h2", True, True, False, False),
        ("li2", False, False, True, False),
    ],
)
def test_relaxed_density_field_derivative(name, cp, fit, spin, pcm):
    # A spin-dependent field must be reversed for a negative-spin fragment.
    mf = reference(name, uhf=spin, fit=fit)
    if pcm:
        from pyscf.solvent.pcm import PCM

        solv = PCM(mf.mol).set(
            method="C-PCM",
            eps=20.0,
            lebedev_order=11,
            surface_discretization_method="ISWIG",
        )
        mf = mf.copy().PCM(solv).run()
    _, frags, spins = SYSTEMS[name]
    scales = (0.51, 0.36)
    r = eda.eda(
        mf,
        frags,
        spins=spins,
        counterpoise=cp,
        double_hybrid=scales,
        ri_auxbasis=AUX,
        frozen="auto",
    )
    _closure(r)
    assert r["mp2_density"] == "relaxed"
    if pcm:
        assert abs(r["solvent"] - sum(r["solvent_components"].values())) < 1e-10
    for part in (r, *r["fragments"]):
        assert part["mp2_residual"] < 1e-7

    def e(h):
        ad = _diff_mp2(mf, r["mp2_frozen"], scales, h, spin)
        for f in r["fragments"]:
            coeff = -1.0 if spin and f["spin"] < 0 else 1.0
            ad -= _diff_mp2(f["mf"], f["mp2_frozen"], scales, h * coeff, spin)
        return ad

    ref = np.sum(r["dm_mp2_correction"] * _field(mf, spin))
    estimates = [(e(h) - e(-h)) / (2 * h) for h in (1.6e-3, 0.8e-3)]
    assert abs((4 * estimates[1] - estimates[0]) / 3 - ref) < 3e-7


def test_wrapped_and_preparation(tmp_path):
    _, frags, _ = SYSTEMS["hh"]
    mol = reference("hh").mol
    wrapped = solvent_corr.double_hybrid(
        mol, grid_level=1, ri_auxbasis=AUX, conv_tol=1e-12
    ).run()
    base = eda.eda(wrapped._scf, frags)
    target = gto.M(atom="H 0 0 0; H 0 0 .73", basis=mol.basis, verbose=0)
    relaxed = solvent_corr.double_hybrid(
        target, grid_level=1, ri_auxbasis=AUX, conv_tol=1e-12
    ).run()
    r = eda.eda(wrapped, frags, relaxed=[target.atom_coords(), relaxed.e_tot])
    _closure(r)
    assert abs(r["mp2_adduct"] - wrapped.e_corr) < 1e-11
    for energy, f in zip(r["preparation_fragments"], r["fragments"]):
        assert abs(f["energy_own"] - relaxed.e_tot - energy) < 1e-9
    assert abs(r["total"] - r["interaction"] - r["preparation"]) < 1e-12
    for key in ("orbital", "pauli", "electrostatic", "orbital_ts"):
        assert abs(base[key] - r[key]) < 1e-10
    for key in ("eigenvalues", "energies"):
        np.testing.assert_allclose(
            base["nocv"]["total"][key], r["nocv"]["total"][key], atol=1e-10, rtol=0.0
        )
    assert "MP2 correlation" in eda.table(r)
    assert "MP2 correlation" not in eda.table(base)
    out = tmp_path / "mp2.cube"
    cub = eda.write_cube(r, out, kind="mp2", nx=10, ny=11, nz=12)
    assert cub.shape == (10, 11, 12)
    assert out.is_file()
    plain = eda.eda(
        wrapped._scf,
        frags,
        double_hybrid="b2-plyp",
        ri_auxbasis=AUX,
        mp2_density="none",
    )
    assert abs(plain["interaction"] - r["interaction"]) < 1e-10
    assert "dm_mp2_correction" not in plain
    with pytest.raises(ValueError, match="compute an MP2"):
        eda.deformation_density(plain, kind="mp2")
    with pytest.raises(ValueError, match="pairs"):
        eda.deformation_density(r, kind="mp2", pair=0)
    with pytest.raises(ValueError, match="channel"):
        eda.deformation_density(r, kind="mp2", channel="up")


def test_signed_fragment_reversal():
    mf = reference("li2")
    _, frags, spins = SYSTEMS["li2"]
    args = dict(double_hybrid="B2PLYP", ri_auxbasis=AUX)
    a = eda.eda(mf, frags, spins=spins, **args)
    b = eda.eda(mf, frags, spins=spins[::-1], **args)
    assert abs(a["mp2"] - b["mp2"]) < 1e-12
    assert np.max(abs(a["dm_mp2_fragments"][0] - a["dm_mp2_fragments"][1])) > 1e-6
    for kind in ("mp2", "mp2_orca", "double_hybrid"):
        np.testing.assert_allclose(
            eda.deformation_density(a, kind=kind, channel="alpha"),
            eda.deformation_density(b, kind=kind, channel="beta"),
            atol=2e-9,
            rtol=0.0,
        )


def test_fully_frozen_fragment():
    mf = reference("hh")
    _, frags, _ = SYSTEMS["hh"]
    r = eda.eda(
        mf,
        frags,
        double_hybrid="B2PLYP",
        ri_auxbasis=AUX,
        frozen=1,
        fragment_frozen=[1, 0],
    )
    _closure(r)
    f = r["fragments"][0]
    assert f["mp2"] == f["mp2_own"] == 0.0
    assert not np.any(f["dm_mp2_correction"])
    r = eda.eda(mf, frags, double_hybrid=(0.0, 0.0), ri_auxbasis=AUX)
    assert r["interaction"] == r["interaction_ks"]
    assert not np.any(r["dm_mp2_correction"])


def test_validation():
    mf = reference("hh")
    _, frags, _ = SYSTEMS["hh"]
    wrapped = solvent_corr.MP2(mf, c_os=0.3, c_ss=0.4)
    cases = [
        ("B2PLYP", dict(frozen=1), "summing"),
        ("B2PLYP", dict(frozen=-1), "nonnegative"),
        ("B2PLYP", dict(frozen=1, fragment_frozen=[1]), "one count"),
        ("B2PLYP", dict(frozen=1, fragment_frozen=1), "one count"),
        ("B2PLYP", dict(frozen=2, fragment_frozen=[2, 0]), "exceeds"),
        ("B2PLYP", dict(mp2_density="bad"), "mp2_density"),
        ("B2PLYP", dict(dh_dispersion="unknown"), "d3bj"),
        ("B2PLYP", dict(dh_dispersion=("b2plyp", "d4", 1)), "boolean"),
        ("DSD-BLYP/2013", dict(dh_dispersion="d4"), "no D4 fit"),
        ("DSD-BLYP/2013", dict(dh_dispersion=("dsd-blyp", "d3bj")), "must match"),
        ((0.2, 0.2), dict(dh_dispersion="d3bj"), "dh_dispersion"),
        ("B2GPPLYP", {}, "requires KS"),
        ("unsupported", {}, "unknown"),
        ((0.0, np.nan), {}, "finite"),
        ((0.0,), {}, "name or"),
        (None, dict(ri_auxbasis=AUX), "require"),
    ]
    for name, args, msg in cases:
        with pytest.raises(ValueError, match=msg):
            eda.eda(mf, frags, double_hybrid=name, **args)
    with pytest.raises(ValueError, match="come from"):
        eda.eda(wrapped, frags, frozen=0)
    with pytest.raises(NotImplementedError, match="regularized"):
        eda.eda(solvent_corr.MP2(mf, kappa=1.0), frags)
    with pytest.raises(ValueError, match="KS reference"):
        eda.eda(scf.RHF(mf.mol), frags, double_hybrid=(0.3, 0.4))
    other = mf.copy()
    other.disp = "d3bj"
    with pytest.raises(ValueError, match="already has"):
        eda.eda(other, frags, double_hybrid="B2PLYP", dh_dispersion="d3bj")


def test_same_spin_pair_empty_beta():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.65", basis="def2-svp", spin=2, verbose=0)
    mf = dft.UKS(mol, xc=B2)
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    r = eda.eda(mf, [[0], [1]], spins=[1, 1], double_hybrid="B2PLYP", ri_auxbasis=AUX)
    _closure(r)
    assert r["mp2_os"] == 0.0
    assert abs(r["mp2_ss"] - _independent(mf, 0, 0.27, 0.27)[0][1]) < 1e-11
    assert not np.any(r["dm_mp2_correction"][1])
    sos = eda.eda(mf, [[0], [1]], spins=[1, 1], double_hybrid=(0.5, 0.0), ri_auxbasis=AUX)
    assert sos["mp2"] == 0.0
    assert not np.any(sos["dm_mp2_correction"])


def test_default_fit_uses_full_basis_name():
    atoms, frags, _ = SYSTEMS["hh"]
    mol = gto.M(atom=atoms, basis="def2-svp", verbose=0)
    mf = dft.RKS(mol, xc=B2)
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    r = eda.eda(mf, frags, double_hybrid="B2PLYP", mp2_density="none")
    assert r["ri_auxbasis"] == df.make_auxbasis(mol, mp2fit=True)
    for part in r["fragments"]:
        ref = solvent_corr.MP2(part["mf_own"], r["ri_auxbasis"], c_os=0.27, c_ss=0.27).kernel()
        assert abs(part["mp2_own"] - ref) < 1e-13


def test_orca_reference():
    import json
    from benchmarks.eda_dh import ARCHIVE, CASES, compare

    archive = json.loads(ARCHIVE.read_text())
    assert archive["program"] == "ORCA 7.0.0"
    records = archive["results"]
    assert set(records) == set(CASES)
    for key, data in records.items():
        case = CASES[key]
        inputs = case.inputs()
        assert all("Density " + case.density in s for s in inputs.values())
        for k, field in (("mp2", "correlations"), ("interaction", "totals")):
            adduct, x, y = data[field]
            assert abs(adduct - x - y - data["terms"][k]) < 2e-9
        if data["status"] == "normal":
            assert data["dp_identity"] < 1e-12
            assert data["dp_vs_pure"] > 0.01
            assert len(data["nocv"]) == 1 + case.uks
            if case.dispersion:
                assert abs(sum(data["adld"]) - data["terms"]["dispersion"]) < 3e-9
        else:
            assert data["status"] == "UKS BSSE False BLAS error"
            assert case.uks and not case.cp
            assert "nocv" not in data and "dp" not in data

    # ORCA's open-shell quadrature defect scales with the endpoint weight.
    def residual(key):
        terms = records[key]["terms"]
        return sum(terms.values()) - 2 * terms["interaction"]

    assert abs(residual("nh2h2-midpoint")) < 1e-9
    assert abs(residual("nh2h2-boole") - 7 / 15 * residual("nh2h2")) < 1e-9
    assert residual("nh2h2") > 1e-5

    # A scaled opposite/same-spin case and a UKS endpoint-only control.
    for name in ("hh-DSD-PBEP86", "hh-uks-own-unrelaxed"):
        errors = compare(CASES[name], records[name], {}, False)
        assert abs(errors["mp2"]) < 1e-8
        assert errors["pure"] < 3e-7
        assert abs(errors["interaction"]) < 2e-6


@pytest.mark.parametrize("version,atm", [("d3bj", False), ("d4", True), ("d4", False)])
def test_dispersion_adld_and_preparation(version, atm):
    pytest.importorskip("pyscf.dispersion")
    from pyscf.dispersion import dftd3, dftd4

    model = dftd4.DFTD4Dispersion if version == "d4" else dftd3.DFTD3Dispersion
    mf = reference("hh")
    _, frags, _ = SYSTEMS["hh"]
    args = dict(double_hybrid="B2PLYP", ri_auxbasis=AUX, mp2_density="none")
    xyz = np.array([[0, 0, 0], [0, 0, 1.39]])
    base = eda.eda(mf, frags, **args, relaxed=[xyz, None])
    variant = version if version != "d4" or atm else ("b2plyp", version, atm)
    r = eda.eda(mf, frags, **args, dh_dispersion=variant, relaxed=[xyz, None])
    _closure(r)

    def energy(mol):
        return float(
            model(mol, xc="b2plyp", version=version, atm=atm).get_dispersion()["energy"]
        )

    parts = [energy(f["mf_own"].mol) for f in r["fragments"]]
    value = energy(mf.mol) - sum(parts)
    relaxed = gto.M(atom=[("H", x) for x in xyz], unit="Bohr", basis="6-31g", verbose=0)
    assert abs(r["dispersion"] - value) < 1e-13
    assert abs(r["adld"].atoms.sum() - value) < 1e-13
    assert abs(r["bsse"] - base["bsse"]) < 1e-11
    assert abs(r["interaction"] - base["interaction"] - value) < 1e-11
    assert abs(r["preparation"] - base["preparation"] - parts[0] + energy(relaxed)) < 1e-11


def test_orca_parameters():
    xc, os, ss = eda.double_hybrid_parameters("DSD-PBEP86/2013", orca7=True)
    assert "P86VWN" not in xc and "GGA_C_P86" in xc
    assert (os, ss) == (0.51, 0.36)
    assert "P86VWN" in eda.double_hybrid_parameters("DSD-PBEP86/2013")[0]
    _, frags, _ = SYSTEMS["hh"]
    for orca7, expected in ((False, 0.333333), (True, 0.33)):
        xc, _, _ = eda.double_hybrid_parameters("PBE-QIDH", orca7=orca7)
        mf = dft.RKS(reference("hh").mol, xc=xc)
        mf.grids.level = 1
        mf.run(conv_tol=1e-11)
        r = eda.eda(mf, frags, double_hybrid="PBE-QIDH", ri_auxbasis=AUX, mp2_density="none")
        assert r["mp2_scale"] == (expected, expected)


def test_revdsd_dispersion_parameters():
    pytest.importorskip("pyscf.dispersion")
    name = "REVDSD-PBEP86/2021"
    _, frags, _ = SYSTEMS["hh"]
    mf = dft.RKS(reference("hh").mol, xc=eda.double_hybrid_parameters(name, orca7=True)[0])
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    r = eda.eda(
        mf,
        frags,
        double_hybrid=name,
        ri_auxbasis=AUX,
        mp2_density="none",
        dh_dispersion="d4",
        adld=False,
        counterpoise=False,
    )
    _closure(r)
    assert "adld" not in r
    assert abs(r["dispersion_adduct"] + 0.0003382302314340) < 2e-11
    assert abs(r["dispersion"] + 0.0002033768) < 1e-10


@pytest.mark.parametrize(
    "name,scales",
    [
        ("DSD-BLYP", (0.46, 0.37)),
        ("DSD-BLYP/2013", (0.47, 0.40)),
        ("DSD-PBEP86", (0.53, 0.25)),
        ("DSD-PBEP86/2013", (0.52, 0.22)),
        ("DSD-PBEB95", (0.46, 0.09)),
    ],
)
def test_joint_d3bj_fit(name, scales):
    import json

    pytest.importorskip("pyscf.dispersion")
    from benchmarks.eda_dh import ARCHIVE, CASES, compare

    xc, os, ss = eda.double_hybrid_parameters(name, orca7=True, dh_dispersion="D3BJ")
    assert (os, ss) == scales
    if name in PARAMETERS:
        plain = eda.double_hybrid_parameters(name, orca7=True)
        assert plain[0] != xc
        assert plain[1:] != scales
        wrong = reference("hh").copy()
        wrong.xc = plain[0]
        with pytest.raises(ValueError, match="same dh_dispersion"):
            eda.eda(wrong, SYSTEMS["hh"][1], double_hybrid=name, dh_dispersion="d3bj")
    key = f"hh-{name.replace('/', '_')}-d3bj"
    arch = json.loads(ARCHIVE.read_text())["results"]
    errors = compare(CASES[key], arch[key], {}, False)
    # The B95 meta-GGA is more grid sensitive. Its two grid controls in
    # benchmarks.eda_dh_audit vary both programs' quadratures independently.
    b95 = name == "DSD-PBEB95"
    assert abs(errors["mp2"]) < (1.2e-7 if b95 else 2e-8)
    assert abs(errors["interaction"]) < (6e-6 if b95 else 1e-6)
    assert abs(errors["dispersion"]) < 1e-10
    assert errors["adld"] < 1e-9
