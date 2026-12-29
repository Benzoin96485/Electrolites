"""The projected local wavefunction against explicit full determinants."""

import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf

from electrolites import dlpno_nevpt2 as local
from electrolites import mrpt2_ref as ref
from electrolites import nevpt2_density as host


BASE = dict(t_cut_do=0, t_cut_mkn=0, thresh=1e-9, conv_tol=1e-11)


@pytest.fixture(scope="module")
def beryllium():
    m = gto.M(atom="Be 0 0 0; H 0 0 1.4; H .4 0 -1.6", basis="sto-3g", verbose=0)
    return mcscf.CASCI(scf.RHF(m).run(conv_tol=1e-12), 2, 2).run()


def full_space(mc, result, *, nfrozen=0):
    mo = mc.mo_coeff.copy()
    mo[:, nfrozen : mc.ncore] = result.localized
    return ref.Reference(
        mc.mol, mo, mc.ci, mc.ncore - nfrozen, mc.ncas, mc.nelecas, nfrozen=nfrozen
    ), mo[:, nfrozen:]


def direct_density(m, one, options):
    ci = one.reshape(m.c0.shape)

    def d(x):
        return np.asarray(fci.direct_spin1.make_rdm1s(x, m.norb, m.nelec))

    full = d(m.c0 + ci)
    if options.order == "first":
        return full - d(ci)
    norm = np.vdot(ci, ci)
    if options.normalization == "expanded":
        return full - norm * d(m.c0)
    return full / (1 + norm)


def explicit_amplitudes(m, tensors):
    """Apply every nonzero ordered raw operator to the embedded CAS vector."""
    space = m.full_space()
    offsets = dict.fromkeys("ij", 0)
    offsets.update(dict.fromkeys("tuv", m.ncore))
    offsets.update(dict.fromkeys("ab", m.ncore + m.ncas))
    one = np.zeros_like(m.c0)
    for name, tensor in tensors.items():
        first, second, axes = host.CLASSES[name]
        for index in zip(*np.nonzero(tensor)):
            ids = {k: offsets[k] + i for k, i in zip(axes, index)}
            a, i, b, j = (ids[k] for k in first + second)
            one += tensor[index] * space.apply(a, i, space.apply(b, j, m.c0))
    return one.ravel()


def projected_vectors(m, result, raw):
    """Project actual determinant vectors onto the supplied pair domains.

    No active channel maps from the local implementation enter. For G,
    diagonalize the removal problem with a fixed hole and a repeated
    particle. Their constant external diagonal cancels from the eigenvectors.
    """
    nc, n, nv = m.ncore, m.ncas, m.nvir
    v = nc + n
    holes, act, ext = range(nc), range(nc, v), range(v, m.norb)
    ops = ref.class_operators(nc, n, nv)
    zero = np.zeros((nv, 0))

    def domain(k, key):
        return result.spaces.get((k, key), zero)

    vec = {k: raw[k] for k in "ABCF"}
    for k in "DE":
        groups = {}
        for ((p, i), (q, j)), row in zip(ops[k], raw[k]):
            key = (i,) if k == "D" else tuple(sorted((i, j)))
            signature = min(p, v), i, min(q, v), j
            groups.setdefault((key, signature), []).append(row)
        vec[k] = np.vstack(
            [domain(k, key).T @ np.array(rows) for (key, _), rows in groups.items()]
        )

    def both(x, u):
        return np.einsum("aP,bQ,abd->PQd", u, u, x, optimize=True).reshape(
            -1, m.c0.size
        )

    x = dict(zip(ops["H"], raw["H"]))
    parts = []
    for i in holes:
        for j in range(i, nc):
            block = np.array(
                [
                    [x[((a, i), (b, j)) if a <= b else ((b, j), (a, i))] for b in ext]
                    for a in ext
                ]
            )
            parts.append(both(block, domain("H", (i, j))))
    vec["H"] = np.vstack(parts)
    x = dict(zip(ops["G"], raw["G"]))
    probe = np.array([x[((v, 0), (v, t))] for t in act])
    w = ref.orthonormal_basis(probe @ probe.T, 1e-9, scaled=False)
    h = probe @ m.h0_dyall(probe)[0].T
    e, rotation = np.linalg.eigh(w.T @ h @ w)
    assert len(e) == n and min(np.diff(e)) > 1e-6
    parts = []
    for i in holes:
        block = np.array(
            [[[x[((a, i), (b, t))] for b in ext] for a in ext] for t in act]
        )
        for r, row in enumerate((w @ rotation).T):
            parts.append(both(np.tensordot(row, block, axes=1), domain("G", (i, r))))
    vec["G"] = np.vstack(parts)
    return vec


def direct_solution(m, result=None):
    raw = m.vectors()
    vec = raw if result is None else projected_vectors(m, result, raw)
    h0 = m.full_space().apply_2e(m.h1, m.eri, m.c0).ravel()
    psi = np.zeros(m.c0.size)
    energy = {}
    for k, x in vec.items():
        w = ref.orthonormal_basis(x @ x.T, 1e-9, scaled=False)
        if w.shape[1]:
            y = w.T @ x
            b = y @ m.h0_dyall(y)[0].T
            state = y.T @ np.linalg.solve(b, -(y @ h0))
            psi += state
            energy[k] = float(state @ h0)
        else:
            energy[k] = 0.0
    return psi, energy


@pytest.mark.parametrize("cut", [0, 1e-6, 1e-5, 1e-4, 1e-3])
def test_projected_wavefunction_in_determinant_space(beryllium, cut):
    mc = beryllium
    options = local.DensityOptions(keep_amplitudes=True)
    result = local.dlpno_nevpt2(
        mc, t_cut_pno=cut, density=options, return_spaces=True, **BASE
    )
    d = result.density
    m, coeff = full_space(mc, result)
    psi, terms = direct_solution(m, result if cut else None)
    if cut:
        assert any(b < a for row in result.ranks.values() for a, b in row.values())
        assert abs(result.e_corr - sum(terms.values())) > 1e-9
    assert max(abs(v - result.projected[k]) for k, v in terms.items()) < 1e-10
    assert np.linalg.norm(psi - explicit_amplitudes(m, d.amplitudes)) < 1e-9
    assert abs(np.vdot(psi, psi) - result.norm) < 1e-10
    assert max(abs(v - result.norm_class[k]) for k, v in d.norm_class.items()) < 1e-10
    expected = coeff @ direct_density(m, psi, options) @ coeff.T
    assert np.max(abs(expected - d.dm1s_ao)) < 1e-9
    compact = local.dlpno_nevpt2(
        mc, t_cut_pno=cut, density=local.DensityOptions(storage="local"), **BASE
    ).density
    assert np.max(abs(expected - compact.dm1s_ao)) < 1e-9
    assert abs(compact.norm - psi @ psi) < 1e-10
    assert compact.amplitudes is None
    assert d.reference_weight == result.reference_weight
    assert d.norm == result.norm
    assert np.max(abs(d.dm1s.trace(axis1=1, axis2=2) - mc.mol.nelec)) < 1e-10
    assert np.min(d.occupations) > -1e-10
    assert np.max(d.occupations) < 2 + 1e-10
    assert (
        np.max(
            abs((d.natural_orbitals * d.occupations) @ d.natural_orbitals.T - d.dm1_ao)
        )
        < 1e-10
    )


@pytest.mark.parametrize(
    "order,normalization", [("first", "exact"), ("full", "exact"), ("full", "expanded")]
)
def test_normalization_and_truncation(beryllium, order, normalization):
    mc = beryllium
    options = local.DensityOptions(order=order, normalization=normalization)
    kwargs = dict(**BASE, t_cut_pno=1e-5, return_spaces=True, density=options)
    result = local.dlpno_nevpt2(mc, **kwargs)
    plain = local.dlpno_nevpt2(mc, pno_correction=False, **kwargs)
    assert not np.isclose(result.e_corr, plain.e_corr, rtol=0, atol=1e-9)
    assert np.max(abs(result.density.dm1s - plain.density.dm1s)) < 1e-11
    m, c = full_space(mc, result)
    wave, _ = direct_solution(m, result)
    expected = c @ direct_density(m, wave, options) @ c.T
    d = result.density
    assert np.max(abs(d.dm1s_ao - expected)) < 1e-9
    assert set(d.norm_class) == set("ACD" if order == "first" else "ABCDEFGH")
    assert d.amplitudes is None
    assert d.e_tot == result.e_tot
    assert abs(d.norm - wave @ wave) < 1e-10
    assert np.allclose(d.dm1s.trace(axis1=1, axis2=2), mc.mol.nelec, atol=1e-10, rtol=0)
    kwargs["density"] = local.DensityOptions(
        storage="local", order=order, normalization=normalization
    )
    compact = local.dlpno_nevpt2(mc, **kwargs).density
    assert np.max(abs(compact.dm1s_ao - expected)) < 1e-9
    assert set(compact.norm_class) == set(d.norm_class)


@pytest.mark.parametrize(
    "atoms,spin,n,nfrozen",
    [
        ("N 0 .04 0;H .1 .92 -.41;H 0 -.99 -.47", 1, 3, 1),
        ("H 0 0 0;H 0 0 1.1;H 0 1.3 .2; H .3 .2 2.4", 2, 2, 0),
        ("H 0 0 0;H 0 0 1.1", 0, 2, 0),
    ],
)
def test_open_shell_zero_spaces_and_frozen_core(atoms, spin, n, nfrozen):
    mol = gto.M(atom=atoms, spin=spin, basis="sto-3g", verbose=0)
    mc = mcscf.CASCI(scf.ROHF(mol).run(conv_tol=1e-12), n, n).run()
    result = local.dlpno_nevpt2(
        mc, nfrozen=nfrozen, t_cut_pno=0, density=local.DensityOptions(), **BASE
    )
    m, c = full_space(mc, result, nfrozen=nfrozen)
    psi, _ = direct_solution(m)
    expected = c @ direct_density(m, psi, result.density.options) @ c.T
    frozen = mc.mo_coeff[:, :nfrozen]
    expected += frozen @ frozen.T
    assert np.max(abs(result.density.dm1s_ao - expected)) < 1e-9
    compact = local.dlpno_nevpt2(
        mc,
        nfrozen=nfrozen,
        t_cut_pno=0,
        density=local.DensityOptions(storage="local"),
        **BASE,
    ).density
    assert np.max(abs(compact.dm1s_ao - expected)) < 1e-9
    assert np.max(abs(result.density.dm1s.trace(axis1=1, axis2=2) - mol.nelec)) < 1e-10


def test_presets_ordered_exchange_and_diis_windows(beryllium):
    mc = beryllium
    opts = dict(
        preset="NormalPNO",
        t_cut_do=0,
        t_cut_mkn=0,
        t_cut_pno=1e-5,
        t_cut_fock=0,
        density=local.DensityOptions(keep_amplitudes=True),
        conv_tol=1e-10,
        thresh=1e-9,
    )
    r = local.dlpno_nevpt2(mc, **opts)
    iterative = local.dlpno_nevpt2(
        mc, diis=local.DIISOptions(active_batch=1), h_backend="cpu", **opts
    )
    assert np.max(abs(iterative.density.dm1s - r.density.dm1s)) < 1e-8
    assert any(k[0] == "D" and k[1] > 0 for k in iterative.diis_reports)
    m, c = full_space(mc, iterative)
    psi = explicit_amplitudes(m, iterative.density.amplitudes)
    expected = c @ direct_density(m, psi, iterative.density.options) @ c.T
    assert np.max(abs(iterative.density.dm1s_ao - expected)) < 1e-9
    assert abs(psi @ psi - iterative.norm) < 1e-10
    opts["density"] = local.DensityOptions(storage="local")
    compact = local.dlpno_nevpt2(
        mc, diis=local.DIISOptions(active_batch=1), h_backend="cpu", **opts
    )
    assert np.max(abs(compact.density.dm1s_ao - expected)) < 1e-9


def test_rotation_and_solver_solution_are_independent(beryllium):
    from copy import copy

    mc = copy(beryllium)
    kwargs = dict(t_cut_pno=0, **BASE)
    rotation = np.array([[0.6, 0.8], [-0.8, 0.6]])
    before = local.dlpno_nevpt2(mc, **kwargs)
    assert before.density is None
    a = local.dlpno_nevpt2(mc, density=local.DensityOptions(), **kwargs)
    assert abs(before.e_corr - a.e_corr) < 1e-13
    n = mc.ncore
    mc.mo_coeff = mc.mo_coeff.copy()
    mc.mo_coeff[:, :n] = mc.mo_coeff[:, :n] @ rotation.T
    mc.mo_coeff[:, n : n + 2] = mc.mo_coeff[:, n : n + 2] @ rotation
    mc.mo_coeff[:, n + 2 : n + 4] = mc.mo_coeff[:, n + 2 : n + 4] @ rotation.T
    mc.ci = fci.addons.transform_ci_for_orbital_rotation(
        mc.ci, mc.ncas, mc.nelecas, rotation
    )
    b = local.dlpno_nevpt2(mc, density=local.DensityOptions(), **kwargs)
    assert abs(a.e_corr - b.e_corr) < 1e-10
    assert np.max(abs(a.density.dm1s_ao - b.density.dm1s_ao)) < 1e-9
    assert np.max(abs(a.density.dipole() - b.density.dipole())) < 1e-9


@pytest.mark.parametrize("storage", ["dense", "local"])
def test_mixed_spin_reused_core_and_masks(storage):
    from benchmarks import dlpno_nevpt2_states as controls

    case = controls.origins.load(controls.DATA)["CH2mix"]
    mc = controls.reference(case)
    d = local.DensityOptions(storage=storage)
    kwargs = dict(
        core=local.CoreOptions(),
        preset="NormalPNO",
        roots=[2, 0, 1],
        density=d,
        inactive_basis="first",
    )
    with pytest.raises(ValueError, match="keep_results"):
        local.dlpno_nevpt2_states(mc, **kwargs)
    roots = local.dlpno_nevpt2_states(mc, keep_results=True, **kwargs)
    s = mc.mol.intor_symmetric("int1e_ovlp")
    for row in roots.states:
        assert row.inactive_root == 2
        z = row.result.density
        assert (
            np.max(
                abs(z.dm1s.trace(axis1=1, axis2=2) - np.asarray(row.nelecas) - mc.ncore)
            )
            < 1e-10
        )
        assert abs(np.trace(s @ z.dm1_ao) - mc.mol.nelectron) < 1e-8
        assert abs(z.occupations[0] - 2) < 1e-10
    assert abs(roots.by_index(0).result.density.dm1s[0].trace() - 5) < 1e-10


def test_degenerate_removal_back_transformation():
    from electrolites._nevpt2_pairs import Channels

    rng = np.random.default_rng(234)
    p = rng.normal(size=(2, 3))
    q = np.sqrt(3.0) * np.array([[0.6, 0.8], [-0.8, 0.6]]) @ p
    f = np.vstack([np.hstack([p, p]), np.hstack([q, -q])])
    inverse = np.linalg.pinv(f).T
    m = Channels(np.ones(4), f, np.array([1, 1, -1, -1]), 1, 2, inverse)
    groups = list(m.by_energy(split=True))
    # Rotation of a degenerate removal sector must cancel between the
    # forward and inverse transforms, including both exchange parities.
    assert len(groups) == 2
    assert (
        np.max(abs(sum(x.inverse.T @ x.project for x in groups) - inverse.T @ f))
        < 1e-12
    )


def test_local_density_preflights_at_retained_ranks(beryllium, monkeypatch):
    from electrolites._nevpt2_local_density import LocalSectors

    def reject(*args):
        pytest.fail("local spin tensors were constructed before the budget check")

    opts = dict(t_cut_pno=0, **BASE)
    full = local.dlpno_nevpt2(
        beryllium, density=local.DensityOptions(storage="local"), **opts
    )
    limit = full.density.plan.estimated_bytes / 1e6
    monkeypatch.setattr(LocalSectors, "_initialize", reject)
    for budget in (1e-8, 0.99 * limit):
        with pytest.raises(MemoryError, match="local storage"):
            local.dlpno_nevpt2(
                beryllium,
                density=local.DensityOptions(storage="local", workspace_mb=budget),
                **opts,
            )


def test_local_density_uses_retained_particle_spaces(monkeypatch):
    from benchmarks import dlpno_nevpt2_presets as presets

    case = presets.load_archive("water")["CH2-W3"]
    mc = presets.reference(case, 1600)
    opts = dict(nfrozen=case["nfrozen"], **presets.water.options("Default"))
    with pytest.raises(MemoryError, match="local density"):
        local.dlpno_nevpt2(mc, density=local.DensityOptions(workspace_mb=4), **opts)

    def reject(*args):
        pytest.fail("the dense spin tensor path was called")

    monkeypatch.setattr(host, "first_order", reject)
    d = local.dlpno_nevpt2(
        mc, density=local.DensityOptions(storage="local", workspace_mb=4), **opts
    ).density
    assert d.plan.amplitude_bytes < 10**6
    assert d.plan.estimated_bytes < d.plan.workspace_bytes
    assert abs(d.norm - 0.18143375219) < 1e-8
    assert np.max(abs(d.dipole() - [-0.001215084, 0.003679797, -1.51701670])) < 2e-7


def test_density_guards(beryllium):
    for values in [
        dict(order="relaxed"),
        dict(normalization="none"),
        dict(order="first", normalization="expanded"),
        dict(keep_amplitudes=1),
        dict(storage="other"),
        dict(storage="local", keep_amplitudes=True),
        dict(workspace_mb=False),
        dict(workspace_mb=np.nan),
        dict(workspace_mb=-1),
    ]:
        with pytest.raises(ValueError):
            local.DensityOptions(**values)
    with pytest.raises(TypeError, match="DensityOptions"):
        local.dlpno_nevpt2(beryllium, density=True)
    with pytest.raises(MemoryError, match="local density"):
        local.dlpno_nevpt2(beryllium, density=local.DensityOptions(workspace_mb=0.0001))
    a = local.dlpno_nevpt2(
        beryllium, density=local.DensityOptions(order="first")
    ).density
    b = local.dlpno_nevpt2(beryllium, density=local.DensityOptions()).density
    assert a.plan.amplitude_bytes < b.plan.amplitude_bytes
    assert a.plan.estimated_bytes < b.plan.estimated_bytes


def test_orca_density_paths():
    from benchmarks import dlpno_nevpt2_density_paths as paths

    data = paths.states.origins.load(paths.DATA)
    paths.verify(data, names=["C_00", "C_01", "N_00", "N_10"])


def test_orca_selected_density_controls():
    from benchmarks import dlpno_nevpt2_density as probe

    data = probe.load()
    assert sum(len(c.get("states", ())) for c in data.values()) == 94
    for name, tag, order in probe.jobs():
        entry = data[f"{name}-{tag}-{order}"]
        if tag == "Default":
            assert entry == {"error": probe.ERROR}
            continue
        for state in entry["states"]:
            assert abs(state["weight"] - state["norm"] ** -0.5) < 2e-9
            assert np.max(abs(state["ao"] - state["ao"].T)) == 0
    probe.verify(data, names=["CH2", "CH2mix", "CH2sel", "H2COfirst"])


def test_gpu_active_projection_density(beryllium):
    cp = pytest.importorskip("cupy")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        count = 0
    if not count:
        pytest.skip("requires a CUDA device")
    opts = dict(**BASE, t_cut_pno=1e-5, density=local.DensityOptions())
    a = local.dlpno_nevpt2(beryllium, **opts)
    b = local.dlpno_nevpt2(beryllium, active_backend="gpu", h_backend="gpu", **opts)
    assert abs(a.norm - b.norm) < 1e-10
    assert np.max(abs(a.density.dm1s_ao - b.density.dm1s_ao)) < 1e-9
    opts["density"] = local.DensityOptions(storage="local")
    c = local.dlpno_nevpt2(beryllium, active_backend="gpu", h_backend="gpu", **opts)
    assert np.max(abs(a.density.dm1s_ao - c.density.dm1s_ao)) < 1e-9


@pytest.mark.parametrize(
    "classes", ["H", "DH", "EH", "GH", "CG", "DG", "FG", "ABCDEFGH"]
)
def test_local_spin_contractions_against_arbitrary_determinant_vectors(classes):
    """Exercise cross terms without physical zeros from a solved reference.

    For every ordered hole tuple, give each class two overlapping particle
    domains of different ranks. Rebuild the full CI vector independently
    by applying ordered operators, including unphysical tensor gauges.
    """
    from itertools import product
    from types import SimpleNamespace

    from electrolites._nevpt2_local_density import LocalSectors

    nc, n, nv = 2, 3, 3
    ne = (2, 1)
    norb = nc + n + nv
    rng = np.random.default_rng(27)
    ci = rng.standard_normal((3, 3))
    ci /= np.linalg.norm(ci)
    c0, electrons = ref.embed_ci(ci, nc, n, ne, norb)
    model = SimpleNamespace(
        ncore=nc, ncas=n, c0=c0, full_space=lambda: ref.FullSpace(norb, electrons)
    )
    sparse = LocalSectors(ci, n, ne, nc, nv, norb, 10**7)
    sparse._initialize()
    dense = {}
    dims = dict(i=nc, j=nc, a=nv, b=nv, t=n, u=n, v=n)
    for name, (_, _, axes) in host.CLASSES.items():
        if name[0] not in classes:
            continue
        dense[name] = np.zeros([dims[x] for x in axes])
        nh, npart = sum(x in "ij" for x in axes), sum(x in "ab" for x in axes)
        active = [x for x in axes if x in "tuv"]
        order = [x for x in axes if x not in "ij"]
        for key in product(range(nc), repeat=nh):
            for rank in (1, 2) if npart else (0,):
                u = np.linalg.qr(rng.standard_normal((nv, rank)))[0] if rank else None
                z = rng.standard_normal((n ** len(active), rank**npart)) * 0.01
                sparse._add(name, key, u, z)
                full = z
                if npart == 1:
                    full = z @ u.T
                if npart == 2:
                    full = u @ z.reshape(-1, rank, rank) @ u.T
                x = full.reshape((n,) * len(active) + (nv,) * npart)
                permutation = [("".join(active) + "ab").index(label) for label in order]
                index = tuple(
                    key["ij".index(k)] if k in "ij" else slice(None) for k in axes
                )
                dense[name][index] += x.transpose(permutation)
    dm, norms = sparse.contract()
    one = explicit_amplitudes(model, dense)
    ci = c0 + one.reshape(c0.shape)
    expected = np.asarray(fci.direct_spin1.make_rdm1s(ci, norb, electrons))
    assert np.max(abs(dm - expected)) < 2e-12
    assert abs(sum(norms.values()) - one @ one) < 1e-12
    if len(classes) == 2:
        components = []
        for k in classes:
            vec = explicit_amplitudes(
                model, {a: b for a, b in dense.items() if a[0] == k}
            )
            components.append(
                np.asarray(
                    fci.direct_spin1.make_rdm1s(vec.reshape(c0.shape), norb, electrons)
                )
            )
        quadratic = np.asarray(
            fci.direct_spin1.make_rdm1s(one.reshape(c0.shape), norb, electrons)
        )
        assert np.max(abs(quadratic - sum(components))) > 1e-7
