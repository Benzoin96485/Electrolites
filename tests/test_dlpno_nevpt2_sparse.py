"""Sparse factors, selected equations and isolated ORCA 7 domain controls."""

import json

import numpy as np
import pytest
from pyscf import gto, mcscf, scf
from pyscf.mrpt import nevpt2

from benchmarks import dlpno_nevpt2_domains as archive
from benchmarks.dlpno_nevpt2_scaling import dimers
from electrolites._nevpt2_domains import Domain
from electrolites._nevpt2_pairs import Channels, Equation
from electrolites.dlpno_nevpt2 import dlpno_nevpt2


@pytest.fixture(scope="module")
def chain():
    return dimers(8)


@pytest.mark.parametrize(
    "opts",
    [
        dict(t_cut_doij=1e-5, t_cut_fock=1e-5),
        dict(
            t_cut_doij=1e-5, t_cut_sc=1e-6, extend_diagonal=True, t_cut_multipole=1e-6
        ),
        dict(t_cut_do=0),
        dict(t_cut_mkn=0),
        dict(t_cut_mkn=0, t_cut_do=0, t_cut_pno=0),
        dict(t_cut_do=1.0),
    ],
)
def test_sparse_factors(chain, opts):
    dense = dlpno_nevpt2(chain, ri_storage="dense", **opts)
    sparse = dlpno_nevpt2(chain, ri_storage="sparse", **opts)
    assert dense.ri_storage == "dense" and sparse.ri_storage == "sparse"
    assert dense.dense_ri_entries == dense.ri_entries == sparse.dense_ri_entries
    assert sparse.fit_sizes == dense.fit_sizes
    assert sparse.skipped == dense.skipped
    assert sparse.ranks == dense.ranks
    assert sparse.fock_links == dense.fock_links
    for k in dense.e_class:
        assert sparse.sc_skipped[k].keys() == dense.sc_skipped[k].keys()
        for field in ("projected", "pno_tail", "dipole_tail", "sc_tail", "e_class"):
            assert abs(getattr(sparse, field)[k] - getattr(dense, field)[k]) < 2e-11
    if opts.get("t_cut_doij"):
        assert sparse.ri_entries < dense.ri_entries / 3
        assert sparse.skipped
    if opts.get("t_cut_sc"):
        assert any(sparse.sc_skipped.values())
        for k in "BEH":
            assert not set(sparse.skipped).intersection(sparse.sc_skipped[k])
        for k in "EH":
            assert not set(sparse.ranks[k]).intersection(sparse.sc_skipped[k])
    if opts.get("t_cut_fock"):
        assert all(sparse.residual_bounds[k] >= v for k, v in sparse.residuals.items())
        assert sum(dropped for _, dropped in sparse.fock_links.values()) > 0
        assert max(sparse.residual_bounds.values()) > 1e-7
        assert max(sparse.residuals.values()) < 1e-10


def test_memory_and_routing(chain, monkeypatch):
    # The factor and metric budget fits sparse tables but cannot hold even
    # the dense table with workspace. SCF and the reference have run already.
    monkeypatch.setattr(chain, "max_memory", 2.0)
    opts = dict(t_cut_doij=1e-5)
    r = dlpno_nevpt2(chain, **opts)
    assert r.ri_storage == "sparse"
    assert 8 * r.ri_entries < 2e6 < 8 * r.dense_ri_entries
    with pytest.raises(MemoryError, match="dense local RI"):
        dlpno_nevpt2(chain, ri_storage="dense", **opts)
    monkeypatch.setattr(chain, "max_memory", 0.01)
    with pytest.raises(MemoryError, match="sparse local RI"):
        dlpno_nevpt2(chain, ri_storage="sparse", **opts)
    for kw in (
        dict(ri_storage="disk"),
        dict(t_cut_fock=-1),
        dict(t_cut_sc=np.inf),
        dict(extend_diagonal=2),
    ):
        with pytest.raises(ValueError):
            dlpno_nevpt2(chain, **kw)


def test_active_only():
    mol = gto.M(atom="H 0 0 0; H 0 0 .82", basis="6-31g", verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 2, 2).run()
    with pytest.raises(ValueError, match="auxiliary basis"):
        dlpno_nevpt2(mc, ri_storage="sparse")
    exact = dlpno_nevpt2(mc)
    assert exact.ri_storage == "direct" and exact.ri_entries == 0
    auto = dlpno_nevpt2(mc, auxbasis="weigend")
    sparse = dlpno_nevpt2(mc, auxbasis="weigend", ri_storage="sparse")
    assert auto.ri_storage == "dense" and sparse.ri_entries > auto.ri_entries
    assert abs(sparse.e_corr - auto.e_corr) < 1e-12
    assert not any(sparse.e_class[k] for k in "ABDEGH")


@pytest.mark.parametrize(
    "atom,spin,n",
    [
        ("N 0 0 .1; H .1 .96 -.5; H -.22 -.97 -.54", 1, 3),
        ("O 0 0 0; H 0 .76 -.5; H 0 -.8 -.45", 0, 2),
    ],
)
def test_class_screen_against_pyscf(atom, spin, n, monkeypatch):
    """In the canonical PAO limit, force six entire classes into their SC tail."""
    mol = gto.M(atom=atom, basis="6-31g", spin=spin, verbose=0)
    mc = mcscf.CASCI(scf.ROHF(mol).run(conv_tol=1e-12), n, n)
    mc.fcisolver.conv_tol = 1e-13
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    mc.kernel()
    opts = dict(localize=False, t_cut_do=0, t_cut_pno=0, thresh=1e-10)
    r = dlpno_nevpt2(mc, t_cut_sc=1, **opts)
    full = dlpno_nevpt2(mc, **opts)
    assert len(r.g_shifts) >= 2
    k_to_call = dict(A="Si", B="Sij", D="Sir", E="Sijr", G="Srsi", H="Sijrs")
    ref = {}

    def capture(k, fn):
        def wrapper(*args, **kwargs):
            norm, energy = fn(*args, **kwargs)
            ref[k] = energy
            return norm, energy

        return wrapper

    for k, call in k_to_call.items():
        monkeypatch.setattr(nevpt2, call, capture(k, getattr(nevpt2, call)))
    nevpt2.NEVPT(mc).kernel()
    for k in k_to_call:
        count = mc.ncore * (mc.ncore + 1) // 2 if k in "BEH" else mc.ncore
        assert len(r.sc_skipped[k]) == count
        assert abs(ref[k] - r.sc_tail[k]) < 1e-11
        assert r.projected[k] == r.pno_tail[k] == 0
        assert full.e_class[k] <= r.e_class[k] + 1e-11
    for k in "CF":
        assert not r.sc_skipped[k]
        assert abs(r.e_class[k] - full.e_class[k]) < 1e-13


@pytest.mark.parametrize("cut", [0, 0.04, 1.0])
def test_fock_graph_against_explicit_two_hole_metric(cut):
    """Expand symmetric and antisymmetric pairs into both orders by hand."""
    f = np.array(
        [
            [-0.6, 0.023, 0.12, 0.07],
            [0.023, -0.5, 0.04, 0.002],
            [0.12, 0.04, -0.8, 0.018],
            [0.07, 0.002, 0.018, -0.7],
        ]
    )
    shifts = np.array([0.5, 0.8])
    eq = Equation("B", Channels(shifts, np.eye(2), np.array([1, -1]), 2, 0), f)
    n = len(f)
    source = np.zeros((2, n, n))
    rng = np.random.default_rng(5)
    basis = []
    for i in range(n):
        for j in range(i, n):
            if (i, j) in ((0, 2), (1, 1), (1, 3)):
                continue
            val = rng.normal(size=2)
            eq.keep(eq.trial((i, j), None, val))
            for k, sign in enumerate((1, -1)):
                if i == j and k == 1:
                    continue
                z = np.zeros_like(source)
                z[k, i, j], z[k, j, i] = 1, sign
                basis.append(z.ravel() / np.linalg.norm(z))
                source += val[k] * z
    u = np.array(basis)

    def matrix(f):
        z = u.reshape(-1, 2, n, n)
        op = shifts[:, None, None] * z - f @ z - z @ f
        return u @ op.reshape(len(u), -1).T

    reduced = f.copy()
    reduced[(abs(f) < cut) & ~np.eye(n, dtype=bool)] = 0.0
    rhs = u @ source.ravel()
    x = np.linalg.solve(matrix(reduced), -rhs)
    energy, _, residual, sqnorm = eq.solve(1e-12, 100, cut)
    assert abs(energy - rhs @ x) < 1e-11
    assert abs(sqnorm - x @ x) < 1e-11
    actual = np.linalg.norm(matrix(f) @ x + rhs)
    assert actual <= residual + eq.dropped_norm * np.sqrt(sqnorm) + 1e-12
    if cut:
        assert actual > 1e-3 and eq.screened_links
    else:
        assert eq.dropped_norm == eq.screened_links == 0


@pytest.mark.parametrize("label", ["NH2-3", "CH2-3", "NH3-3"])
def test_cluster_domains(label):
    record = json.loads(archive.DATA.read_text())[label]
    mc = archive.base.reference(record)
    rows = record["results"]
    zero = dlpno_nevpt2(mc, ri_storage="sparse", **archive.options("zero"))
    assert abs(zero.e_ref - record["e0"]) < 1e-9
    assert abs(zero.e_corr - rows["zero"]["e2"]) < 2e-10
    for k, e in zero.e_class.items():
        assert abs(e - rows["zero"]["terms"][k]) < 2e-10
    for k, info in rows["zero"]["screen"].items():
        assert len(zero.multipole_skipped[k]) == info["skipped"]
        assert abs(sum(zero.multipole_skipped[k].values()) - info["estimate"]) < 2e-12
    assert any(
        key[::-1] not in zero.multipole_skipped["E"]
        for key in zero.multipole_skipped["E"]
    )
    assert rows["zero"]["t_cut_pre"] == 1e-6
    assert rows["zero"]["t_cut_fock"] == 1e-5
    assert record["rejected"] == "TCUTPRE in CASSCF::PTSettings"
    assert all(v["skipped"] for v in rows["zero"]["screen"].values())
    assert abs(rows["zero"]["e2"] - rows["FIC"]["e2"]) > 1e-8
    opts = archive.options("pao")
    pao = dlpno_nevpt2(mc, ri_storage="sparse", **opts)
    unextended = dlpno_nevpt2(mc, **(opts | dict(extend_diagonal=False)))
    for k in pao.e_class:
        assert abs(pao.e_class[k] - rows["pao"]["terms"][k]) < 1e-9
    assert abs(unextended.e_class["H"] - rows["pao"]["terms"]["H"]) > 1e-6
    assert any(
        pao.ranks["H"][i, i][0] > unextended.ranks["H"][i, i][0]
        for i in range(mc.ncore - 1)
    )
    local = dlpno_nevpt2(mc, ri_storage="sparse", **archive.options("default"))
    dense = dlpno_nevpt2(mc, ri_storage="dense", **archive.options("default"))
    for k, e in local.e_class.items():
        assert abs(e - dense.e_class[k]) < 1e-10
        assert abs(e - rows["default"]["terms"][k]) < 2e-10


def test_fitting_population_steps():
    record = json.loads(archive.DATA.read_text())["CH2-3"]
    mc = archive.base.reference(record)
    values = []
    for mkn in (0.0005, 0.00065, 0.0007, 0.0008):
        tag = f"mkn-{mkn}"
        result = dlpno_nevpt2(mc, **archive.options(tag))
        e = result.e_class["F"]
        assert abs(e - record["results"][tag]["terms"]["F"]) < 2e-11
        values.append(e)
    assert values[1] - values[0] > 1e-8
    assert abs(values[2] - values[1]) < 1e-12
    assert values[3] - values[2] > 2e-8


def test_directed_limit():
    """Keeping both directions recovers the packed equation and physical norm."""
    record = json.loads(archive.DATA.read_text())["NH2-3"]
    mc = archive.base.reference(record)
    opts = archive.options("pao")
    both = dlpno_nevpt2(mc, **(opts | dict(t_cut_multipole=1e-30)))
    packed = dlpno_nevpt2(mc, **(opts | dict(t_cut_multipole=0)))
    assert not any(both.multipole_skipped.values())
    assert len(both.ranks["E"]) == 25 and len(packed.ranks["E"]) == 15
    assert abs(both.e_corr - packed.e_corr) < 1e-10
    assert abs(both.norm - packed.norm) < 1e-10
    assert abs(both.pno_tail["E"] - packed.pno_tail["E"]) < 1e-12


def test_multipole_origin_and_orbital_phases():
    """Include the diagonal active moments relative to the molecular mass centre."""
    record = json.loads(archive.DATA.read_text())["CH2-3"]
    opts = archive.options("zero")
    mc = archive.base.reference(record)
    original = dlpno_nevpt2(mc, **opts)
    coords = mc.mol.atom_coords() + np.array([3.8, -7.9, 0.5])
    record["atom"] = [(mc.mol.atom_symbol(i), xyz) for i, xyz in enumerate(coords)]
    c = np.asarray(record["occupied"])
    c[:, 1::2] *= -1
    record["occupied"] = c
    changed = dlpno_nevpt2(archive.base.reference(record), **opts)
    for k in "ABE":
        assert (
            changed.multipole_skipped[k].keys() == original.multipole_skipped[k].keys()
        )
        assert abs(changed.dipole_tail[k] - original.dipole_tail[k]) < 1e-12
        assert abs(changed.e_class[k] - original.e_class[k]) < 1e-10


def test_asymmetric_ordered_equation():
    """Project the full ordered Kronecker operator by hand in distinct domains."""
    rng = np.random.default_rng(13)
    f = np.array([[-0.6, 0.03, -0.1], [0.03, -0.7, 0.05], [-0.1, 0.05, -0.8]])
    n = len(f)
    nv = 4
    w = 0.4
    fv = np.diag([0.1, 0.25, 0.6, 0.89])
    model = Channels(
        np.array([w, w]),
        np.array([[0.5, 0.5], [-np.sqrt(0.75), np.sqrt(0.75)]]),
        np.array([1, -1]),
        2,
        1,
    )
    eq = Equation("E", model, f)
    eq.order_e()
    src = rng.normal(size=(n, n, nv))
    vectors = []
    for i in range(n):
        for j in range(n):
            if (i, j) in ((0, 1), (0, 2), (2, 0)):
                continue
            q = np.linalg.qr(rng.normal(size=(nv, 1 + (i + j) % nv)))[0]
            eps, rot = np.linalg.eigh(q.T @ fv @ q)
            dom = Domain(q @ rot, eps)
            eq.keep(
                eq.ordered_trial(
                    (i, j),
                    dom,
                    (src[i, j] @ dom.u)[None, :],
                    (src[j, i] @ dom.u)[None, :],
                )
            )
            for column in dom.u.T:
                z = np.zeros_like(src)
                z[i, j] = column
                vectors.append(z.ravel())
    u = np.array(vectors)
    a = (
        np.kron(np.eye(n * n), fv + w * np.eye(nv))
        - np.kron(f, np.eye(n * nv))
        - np.kron(np.eye(n), np.kron(f, np.eye(nv)))
    )
    rhs = np.sqrt(2) * src
    x = (-u.T @ np.linalg.solve(u @ a @ u.T, u @ rhs.ravel())).reshape(rhs.shape)
    physical = x - 0.5 * x.swapaxes(0, 1)
    energy, _, residual, norm2 = eq.solve(1e-12, 100)
    assert residual < 1e-12
    assert abs(energy - np.vdot(rhs, physical)) < 1e-11
    assert abs(norm2 - np.vdot(x, physical)) < 1e-11
    rhs[0, 1] = 0
    assert abs(energy - np.vdot(rhs, physical)) > 1e-5
    model.project[0, 0] += 0.1
    with pytest.raises(ValueError, match="matching exchange parities"):
        eq.order_e()


def test_gpu_active_sparse(chain):
    cupy = pytest.importorskip("cupy")
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        count = 0
    if not count:
        pytest.skip("needs a CUDA device")
    opts = dict(
        ri_storage="sparse",
        t_cut_doij=1e-5,
        t_cut_sc=1e-6,
        t_cut_fock=1e-5,
        extend_diagonal=True,
        t_cut_multipole=1e-6,
    )
    host = dlpno_nevpt2(chain, **opts)
    gpu = dlpno_nevpt2(chain, active_backend="gpu", **opts)
    assert host.ri_entries == gpu.ri_entries
    assert host.skipped == gpu.skipped
    for k, e in host.e_class.items():
        assert abs(e - gpu.e_class[k]) < 1e-10
        assert host.sc_skipped[k].keys() == gpu.sc_skipped[k].keys()
