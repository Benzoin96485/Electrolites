"""Double-hybrid EDA-NOCV on a GPU against host and GPU4PySCF DF-(U)MP2."""

import numpy as np
import pytest
from pyscf import gto

from electrolites import eda_nocv as eda
from electrolites.dhdft import DoubleHybrid
from test_eda_dh import AUX, SYSTEMS, _closure, reference

cp = pytest.importorskip("cupy")
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip("CUDA device required", allow_module_level=True)
pytest.importorskip("gpu4pyscf")


@pytest.mark.parametrize(
    "name,fit,counterpoise,mode",
    [
        ("hh", False, False, "relaxed"),
        ("hh", True, True, "none"),
        ("li2", False, False, "unrelaxed"),
        ("nh2h2", True, True, "relaxed"),
        ("h3", False, False, "relaxed"),
    ],
)
def test_device(name, fit, counterpoise, mode):
    atoms, frags, spins = SYSTEMS[name]
    mol = gto.M(atom=atoms, spin=sum(spins), basis="6-31g", verbose=0)
    nf = int(name == "nh2h2")
    dh = DoubleHybrid(
        mol,
        density_fit=fit,
        auxbasis="def2-universal-jkfit",
        ri_auxbasis=AUX,
        xc="B2PLYP",
        frozen=nf,
    )
    dh._scf.grids.level = 1
    dh._scf.conv_tol, dh._scf.conv_tol_grad = 1e-12, 1e-8
    dh.run()
    args = dict(fragments=frags, spins=spins, counterpoise=counterpoise, mp2_density=mode)
    r = eda.eda(dh, **args)
    ref = eda.eda(
        reference(name, fit=fit),
        double_hybrid="B2PLYP",
        ri_auxbasis=AUX,
        frozen=nf,
        **args,
    )
    _closure(r)
    assert abs(r["mp2_adduct"] - dh.e_corr) < 1e-9
    for key in ("mp2", "mp2_os", "mp2_ss", "mp2_uncorrected", "interaction", "bsse"):
        if ref[key] is not None:
            assert abs(r[key] - ref[key]) < 2e-7, key
    if mode == "none":
        assert "dm_mp2_correction" not in r
        return
    for key in ("dm_mp2_correction", "dm_mp2_fragments", "dm_mp2_adduct"):
        assert isinstance(r[key], cp.ndarray)
        np.testing.assert_allclose(cp.asnumpy(r[key]), ref[key], atol=2e-6, rtol=0.0)
    for f in r["fragments"]:
        assert isinstance(f["dm_mp2_correction"], cp.ndarray)
    d = eda.deformation_density(r, kind="mp2_orca")
    assert isinstance(d, cp.ndarray)
    np.testing.assert_allclose(
        cp.asnumpy(d),
        eda.deformation_density(ref, kind="mp2_orca"),
        atol=2e-6,
        rtol=0.0,
    )


@pytest.mark.parametrize("name,method", [("hh", "C-PCM"), ("nh2h2", "IEF-PCM")])
def test_pcm_response(name, method):
    from gpu4pyscf import dft as gdft
    from gpu4pyscf.solvent.pcm import PCM as GPCM
    from pyscf import dft
    from pyscf.solvent.pcm import PCM

    atoms, frags, spins = SYSTEMS[name]
    mol = gto.M(atom=atoms, spin=sum(spins), basis="6-31g", verbose=0)
    xc, _, _ = eda.double_hybrid_parameters("B2PLYP")

    def run(module, pcm):
        mf = (module.UKS if mol.spin else module.RKS)(mol, xc=xc)
        mf.grids.atom_grid, mf.grids.prune = (50, 194), None
        solvent = pcm(mol).set(
            method=method,
            eps=20.0,
            lebedev_order=11,
            surface_discretization_method="ISWIG",
        )
        mf = mf.PCM(solvent).run(conv_tol=1e-11, conv_tol_grad=1e-7)
        r = eda.eda(
            mf,
            frags,
            spins=spins,
            double_hybrid="B2PLYP",
            ri_auxbasis=AUX,
            frozen="auto",
        )
        _closure(r)
        assert abs(r["solvent"] - sum(r["solvent_components"].values())) < 1e-10
        return r

    ref, r = run(dft, PCM), run(gdft, GPCM)
    for key in ("solvent", "interaction", "mp2", "mp2_adduct", "mp2_bsse"):
        assert abs(r[key] - ref[key]) < 2e-7, key
    for key in ("dm_mp2_correction", "dm_mp2_fragments", "dm_mp2_adduct"):
        assert isinstance(r[key], cp.ndarray)
        np.testing.assert_allclose(cp.asnumpy(r[key]), ref[key], atol=2e-6, rtol=0.0)
