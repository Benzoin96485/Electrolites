"""RIJK shared-reference and fitting-domain regression tests."""

import json

import h5py
import numpy as np
import pytest
from pyscf import df, fci, gto, mcscf, scf

from benchmarks import dlpno_nevpt2_presets as archive
from benchmarks.dlpno_nevpt2_water import geometry, reference
from electrolites import mrpt2_ref
from electrolites._nevpt2_domains import ReferenceExchange
from electrolites.dlpno_nevpt2 import canonical_ri_limit, dlpno_nevpt2


@pytest.fixture(scope="module")
def data():
    return json.loads(archive.ARCHIVES["rijk"].read_text())


@pytest.mark.parametrize("label", ["CH2", "NH2", "NH3-3", "N2-6"])
def test_orca_rijk(data, label):
    case = data[label]
    mc = archive.reference(case)
    assert mc.with_df is mc._scf.with_df
    assert abs(mc.e_tot - case["e0"]) < 1e-9
    for tag in ("FIC", "NormalPNO"):
        row = case["results"][tag]
        r = dlpno_nevpt2(mc, **archive.options(case, tag))
        assert (r.ri_storage == "reference") == (tag == "FIC")
        assert abs(r.e_corr - row["e2"]) < 1e-10
        assert max(abs(r.e_class[k] - v) for k, v in row["terms"].items()) < 1e-10
        if tag == "FIC":
            limit = canonical_ri_limit(mc, nfrozen=case["nfrozen"])
            assert abs(limit.e_tot - r.e_tot) < 1e-11
            assert abs(limit.norm - r.norm) < 1e-10
            assert max(abs(limit.e_class[k] - r.e_class[k]) for k in r.e_class) < 1e-11
            assert max(limit.residuals.values()) < 1e-13
            assert limit.ri_entries < r.ri_entries


def test_semicanonical_rotations(data):
    case = data["NH2-3"]
    mc = archive.reference(case)
    base = canonical_ri_limit(mc, nfrozen=1)
    rng = np.random.default_rng(44)
    for section in (slice(1, mc.ncore), slice(mc.ncore + mc.ncas, None)):
        m = mc.mo_coeff[:, section]
        q = np.linalg.qr(rng.normal(size=(m.shape[1], m.shape[1])))[0]
        m[:] = m @ q
    rotated = canonical_ri_limit(mc, nfrozen=1)
    assert abs(rotated.e_tot - base.e_tot) < 1e-10
    assert max(abs(base.e_class[k] - rotated.e_class[k]) for k in base.e_class) < 1e-10
    with pytest.raises(ValueError, match="thresh"):
        canonical_ri_limit(mc, thresh=0)
    with pytest.raises(ArithmeticError, match="residual"):
        canonical_ri_limit(mc, conv_tol=1e-24)


def test_ri_slots_are_distinct(data):
    case = data["CH2"]
    mc = archive.reference(case)
    opts = archive.options(case, "FIC")
    inherited = dlpno_nevpt2(mc, **opts)
    # Deliberately switch only the PT integrals to a smaller auxiliary basis.
    other = dlpno_nevpt2(mc, **(opts | dict(auxbasis="def2-svp-ri")))
    assert abs(other.e_ref - inherited.e_ref) < 1e-12
    assert abs(other.e_corr - inherited.e_corr) > 1e-6
    # Conversely, retain the same fitted active ERIs but switch just
    # the reference mean field to exact JK at these fixed orbitals.
    exact = archive.base._ActiveRI(scf.RHF(mc.mol), mc.ncas, mc.nelecas)
    exact.fit = mc.with_df
    exact.fcisolver = mc.fcisolver
    exact.canonicalization = False
    exact.kernel(mc.mo_coeff)
    assert exact.converged and abs(exact.e_tot - mc.e_tot) > 1e-6


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_reuse_full_fit(storage, data, tmp_path, monkeypatch):
    case = data["NH2-3"]
    mc = archive.reference(case)
    opts = archive.options(case, "NormalPNO") | dict(t_cut_mkn=0)
    explicit = dlpno_nevpt2(mc, ri_storage="dense", **opts)
    if storage == "file":
        path = tmp_path / "reference.h5"
        fit = mc.with_df
        with h5py.File(path, "w") as h5:
            h5[fit._dataname] = np.vstack(list(fit.loop()))
        monkeypatch.setattr(fit, "_cderi", str(path))

    # Fail if the local code tries to rebuild any AO three-center integral.
    def no_rebuild(*args, **kwargs):
        raise AssertionError("unexpected three-center integral build")

    monkeypatch.setattr(df.incore, "aux_e2", no_rebuild)
    r = dlpno_nevpt2(mc, ri_storage="reference", **opts)
    assert r.fit_sizes == explicit.fit_sizes
    assert r.ri_storage == "reference" and r.ri_entries == explicit.ri_entries
    assert r.ranks == explicit.ranks
    for k in r.e_class:
        assert abs(r.e_class[k] - explicit.e_class[k]) < 1e-11


def test_reuse_guards(data, monkeypatch):
    mc = archive.reference(data["CH2"])
    with pytest.raises(ValueError, match="t_cut_mkn=0"):
        dlpno_nevpt2(mc, ri_storage="reference")
    with pytest.raises(ValueError, match="auxbasis override"):
        dlpno_nevpt2(mc, ri_storage="reference", auxbasis="def2-svp-ri", t_cut_mkn=0)
    n = mc.ncore + mc.ncas
    with pytest.raises(MemoryError, match="reference RI"):
        ReferenceExchange(mc.with_df, mc.mo_coeff[:, :n], mc.ncore, 0.01)
    with monkeypatch.context() as patch:
        patch.setattr(mc.with_df, "loop", lambda **kw: iter(()))
        with pytest.raises(ValueError, match="incomplete"):
            ReferenceExchange(mc.with_df, mc.mo_coeff[:, :n], mc.ncore, 1.0)
    with monkeypatch.context() as patch:
        patch.setattr(mc.with_df, "loop", lambda **kw: iter([np.zeros((3, 3))]))
        with pytest.raises(ValueError, match="packed AO"):
            ReferenceExchange(mc.with_df, mc.mo_coeff[:, :n], mc.ncore, 1.0)
    # Small linear residuals do not certify the reference energy.
    monkeypatch.setattr(mc, "energy_nuc", lambda: np.inf)
    for solve in (canonical_ri_limit, dlpno_nevpt2):
        with pytest.raises(ArithmeticError, match="nonfinite"):
            solve(mc)


def test_automatic_auxiliary_basis():
    mol = gto.M(atom="O 0 0 0; H 0 .78 .56; H 0 -.77 .59", basis="def2-svp", verbose=0)
    # PySCF may leave fit.auxbasis unset when it resolves the default basis
    # from the atoms. Local domains need that resolved atom mapping.
    fit = df.DF(mol).build()
    assert fit.auxbasis is None
    mf = scf.RHF(mol).density_fit(with_df=fit).run()
    mc = mcscf.CASCI(mf, 2, 2).density_fit(with_df=fit).run()
    assert mc.converged
    local = dlpno_nevpt2(mc, nfrozen=1)
    explicit = dlpno_nevpt2(mc, nfrozen=1, auxbasis=fit.auxmol.basis)
    assert abs(local.e_corr - explicit.e_corr) < 1e-11


def test_embedded_reference():
    assert len(geometry(26)) == 81
    with pytest.raises(ValueError):
        geometry(27)
    mc, pop = reference(1, 1000)
    assert min(pop) > 0.99
    r = dlpno_nevpt2(mc, nfrozen=2, preset="NormalPNO")
    canonical = dlpno_nevpt2(mc, nfrozen=2, t_cut_mkn=0, t_cut_do=0, t_cut_pno=0)
    assert 1e-6 < abs(r.e_corr - canonical.e_corr) < 3e-5
    assert max(r.residuals.values()) < 1e-10


@pytest.mark.parametrize(
    "atom,spin,n,nf",
    [
        ("O 0 0 0; H 0 .76 -.5; H 0 -.8 -.45", 0, 2, 1),
        ("N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45", 1, 3, 0),
    ],
)
def test_fitted_limit_in_determinant_space(atom, spin, n, nf):
    mol = gto.M(atom=atom, spin=spin, basis="sto-3g", verbose=0)
    mf = scf.ROHF(mol).density_fit(auxbasis=archive.JK_AUX).run()
    mc = mcscf.CASCI(mf, n, n).density_fit(with_df=mf.with_df)
    mc.fcisolver = (fci.direct_spin1 if spin else fci.direct_spin0).FCI(mol)
    mc.kernel()
    assert mc.converged
    result = canonical_ri_limit(mc, nfrozen=nf)
    # Build all MO integrals by solving against the raw Coulomb metric.
    # This bypasses both the packed AO factors and the local solver.
    mo = mc.mo_coeff
    aux = df.addons.make_auxmol(mol, archive.JK_AUX)
    three = np.einsum("ip,jq,ijP->pqP", mo, mo, df.incore.aux_e2(mol, aux))
    pairs = three.reshape(-1, aux.nao)
    fitted = np.linalg.solve(aux.intor_symmetric("int2c2e"), pairs.T)
    eri = (pairs @ fitted).reshape((mol.nao,) * 4)
    ref = mrpt2_ref.Reference(mol, mo, mc.ci, mc.ncore - nf, n, mc.nelecas, nfrozen=nf)
    h = mo.T @ mf.get_hcore() @ mo
    frozen = 2 * np.einsum("pqii->pq", eri[:, :, :nf, :nf]) - np.einsum(
        "piiq->pq", eri[:, :nf, :nf, :]
    )
    ref.efrozen = np.trace((2 * h + frozen)[:nf, :nf])
    ref.h1 = (h + frozen)[nf:, nf:]
    g = ref.eri = eri[nf:, nf:, nf:, nf:]
    ref.fock = (
        ref.h1
        + np.einsum("rs,pqrs->pq", ref.dm1, g)
        - 0.5 * np.einsum("rs,prsq->pq", ref.dm1, g)
    )
    e, terms = mrpt2_ref.solve(
        *ref.build("dyall"), coupled=False, scaled=False, thresh=1e-6
    )
    assert abs(result.e_ref - ref.energy_ref()) < 1e-10
    assert abs(result.e_corr - e) < 1e-11
    assert max(abs(result.e_class[k] - v) for k, v in terms.items()) < 1e-11


@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_limit_no_inactive(basis):
    mol = gto.M(atom="H 0 0 0; H 0 0 .82", basis=basis, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=archive.JK_AUX).run()
    mc = mcscf.CASCI(mf, 2, 2).density_fit(with_df=mf.with_df).run()
    result = canonical_ri_limit(mc)
    assert not any(result.e_class[k] for k in "ABDEGH")
    if basis == "sto-3g":
        assert result.e_corr == result.norm == 0
    else:
        ref = dlpno_nevpt2(mc, t_cut_do=0, t_cut_pno=0, t_cut_mkn=0)
        assert abs(result.e_corr - ref.e_corr) < 1e-11
        assert abs(result.norm - ref.norm) < 1e-11
