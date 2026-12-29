"""End-to-end fifth-order perturbation energies and arbitrary spin references."""

from functools import lru_cache

import numpy as np
import pytest
from pyscf import ao2mo, gto, scf
from pyscf.fci import cistring, direct_uhf

from electrolites import cc_family, mp5
from benchmarks.mp5 import MOLECULES


@lru_cache(None)
def _reference(name, basis="6-31g", unrestricted=False):
    spin, atoms = MOLECULES[name]
    mol = gto.M(atom=atoms, spin=spin, basis=basis, verbose=0)
    ref = scf.UHF if spin or unrestricted else scf.RHF
    mf = ref(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150)
    assert mf.converged
    return mf


def _determinants(mf, nf):
    """Independent Rayleigh–Schrödinger recurrence in a full CI space.

    Use the *full Hamiltonian*, including core Coulomb and exchange,
    and subtract a diagonal zeroth-order Hamiltonian. In particular,
    both the third- and fourth-order CI vectors are solved explicitly.
    """
    mol = mf.mol
    uhf = mf.istype("UHF")
    mos = mf.mo_coeff if uhf else (mf.mo_coeff,) * 2
    c = [a[:, nf:] for a in mos]
    n = c[0].shape[1]
    ne = tuple(k - nf for k in mol.nelec)
    core = np.asarray([x[:, :nf] @ x[:, :nf].T for x in mos])
    veff = scf.UHF(mol).get_veff(mol, core)
    h = [x.T @ (mf.get_hcore() + v) @ x for x, v in zip(c, veff)]
    g = [
        ao2mo.kernel(mol, (a, a, b, b), compact=False).reshape((n,) * 4)
        for a, b in ((c[0], c[0]), (c[0], c[1]), (c[1], c[1]))
    ]
    h2 = direct_uhf.absorb_h1e(h, g, n, ne, 0.5)
    d, r = [], []
    f = mf.get_fock() if uhf else (mf.get_fock(),) * 2
    for a, ff, k in zip(c, f, ne):
        occ = cistring.gen_occslst(range(n), k)
        ee = np.diag(a.T @ ff @ a)[occ].sum(axis=1)
        d.append(ee - ee[0])
        r.append(np.sum(occ >= k, axis=1))
    fock, rank = np.add.outer(*d), np.add.outer(*r)
    ref = np.zeros_like(fock)
    ref[0, 0] = 1

    def ham(x):
        return direct_uhf.contract_2e(h2, x, n, ne).reshape(ref.shape)

    h0 = ham(ref)[0, 0] + fock

    def w(x):
        return ham(x) - h0 * x

    fock[0, 0] = np.inf
    v, e = [ref], {}
    for m in range(1, 6):
        b = w(v[-1])
        e[m] = b[0, 0]
        if m < 5:
            v.append((sum(e[j] * v[m - j] for j in range(1, m)) - b) / fock)

    # Also project 2nd-order CI vectors to check the interpretation
    # of every reported rank pair, including the disconnected subtractions.
    subspace = {k: np.where(rank == i, v[2], 0.0) for i, k in enumerate("sdtq", 1)}
    expect = {"e2": e[2], "e3": e[3]}
    for j, k in enumerate("sdtq"):
        expect["e4_" + k] = np.vdot(subspace[k], w(v[1]))
        wk = w(subspace[k])
        for h in "sdtq"[j:]:
            if h + k != "qs":
                expect["e5_" + h + k] = (1 if h == k else 2) * np.vdot(subspace[h], wk)
    expect["e4_q"] -= e[2] * np.vdot(v[1], v[1])
    expect["e5_qd"] -= 2 * e[2] * np.vdot(v[1], v[2])
    expect["e5_qq"] -= e[3] * np.vdot(v[1], v[1])
    return {f"e{j}": e[j] for j in range(2, 6)}, expect


@pytest.mark.parametrize(
    "name,basis,nf",
    [
        ("h2", "6-31g", 0),
        ("lih", "6-31g", 0),
        ("beh", "6-31g", 0),
        ("beh", "6-31g", 1),
        ("h2o", "sto-3g", 0),
        ("nh2", "sto-3g", 1),
        ("ch2", "sto-3g", 0),
    ],
)
def test_full_ci_recurrence(name, basis, nf):
    mf = _reference(name, basis)
    actual = mp5.kernel(mf, frozen=nf)
    inc, parts = _determinants(mf, nf)
    assert actual.increments == pytest.approx(inc, abs=2e-10, rel=0.0)
    assert actual.parts == pytest.approx(parts, abs=2e-10, rel=0.0)
    assert actual.e_tot == pytest.approx(mf.e_tot + sum(inc.values()), abs=2e-10, rel=0.0)


@pytest.mark.parametrize(
    "name,nf,aux",
    [
        ("h2o", 0, None),
        ("h2o", 1, "cc-pvdz-ri"),
        ("nh2", 1, None),
        ("ch2", 0, "cc-pvdz-ri"),
    ],
)
def test_mp4_agreement(name, nf, aux):
    mf = _reference(name)
    opts = dict(frozen=nf, auxbasis=aux)
    mp4 = cc_family.kernel(mf, "mp4", **opts)
    mp = mp5.kernel(mf, **opts)
    assert {k: mp.parts[k] for k in mp4.parts} == pytest.approx(mp4.parts, abs=2e-12, rel=0.0)
    assert mp.de is mp.e_density is mp.dm1 is mp.dipole is None
    assert mp.converged and mp.backend == "cpu" and mp.estimated_bytes > 0


def test_spin_inversion():
    mf = _reference("nh2")
    m = mf.copy()
    m.mol = mf.mol.copy()
    m.mol.spin *= -1
    m.mo_coeff = mf.mo_coeff[::-1].copy()
    m.mo_occ = mf.mo_occ[::-1].copy()
    m.mo_energy = mf.mo_energy[::-1].copy()
    a = mp5.kernel(mf, frozen=1, gradient=True)
    b = mp5.kernel(m, frozen=1, gradient=True)
    assert a.parts == pytest.approx(b.parts, abs=2e-12, rel=0.0)
    np.testing.assert_allclose(a.dm1, b.dm1[::-1], atol=2e-11, rtol=0.0)
    np.testing.assert_allclose(a.de, b.de, atol=2e-11, rtol=0.0)


def test_closed_shell_limit():
    mf = _reference("h2o")
    a = mp5.kernel(mf, frozen=1, gradient=True)
    b = mp5.kernel(mf.to_uhf(), frozen=1, gradient=True)
    assert a.parts == pytest.approx(b.parts, abs=2e-12, rel=0.0)
    np.testing.assert_allclose(a.dm1, b.dm1, atol=2e-11, rtol=0.0)
    np.testing.assert_allclose(a.de, b.de, atol=2e-11, rtol=0.0)


def test_size_consistency():
    mf = _reference("h2")
    atoms = [
        (mf.mol.atom_symbol(i), r + [dx, 0, 0])
        for dx in (0.0, 500.0)
        for i, r in enumerate(mf.mol.atom_coords())
    ]
    mol = gto.M(atom=atoms, basis=mf.mol.basis, unit="Bohr", verbose=0)
    two = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    a, b = (mp5.kernel(m, gradient=True) for m in (mf, two))
    assert b.parts == pytest.approx({k: 2 * v for k, v in a.parts.items()}, abs=2e-11, rel=0.0)
    np.testing.assert_allclose(b.de, np.vstack((a.de, a.de)), atol=2e-10, rtol=0.0)


def test_arguments():
    mf = _reference("h2")
    with pytest.raises(MemoryError, match="estimate"):
        mp5.kernel(mf, max_memory=1e-6)
    for bad in (
        {"frozen": True},
        {"frozen": 1},
        {"frozen": -1},
        {"backend": "tpu"},
        {"z_tol": np.nan},
        {"max_memory": -1},
    ):
        with pytest.raises(ValueError):
            mp5.kernel(mf, **bad)
    with pytest.raises(TypeError):
        mp5.kernel(mf, gradient="yes")
    for unsuitable in (mf.to_rks(), mf.to_ghf(), mf.x2c(), scf.ROHF(_reference("nh2").mol)):
        with pytest.raises(NotImplementedError):
            mp5.kernel(unsuitable)
    bad = mf.copy()
    bad.converged = False
    with pytest.raises(ValueError, match="converge"):
        mp5.kernel(bad)
    bad = mf.copy()
    bad.mo_occ = np.full_like(mf.mo_occ, 0.5)
    with pytest.raises(ValueError, match="integer"):
        mp5.kernel(bad)
    bad = mf.copy()
    bad.mo_coeff = mf.mo_coeff.copy()
    bad.mo_coeff[:, 1] *= 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        mp5.kernel(bad)
    bad = mf.copy()
    f = mf.get_fock()
    bad.get_fock = lambda *args, **kwargs: -f
    with pytest.raises(ValueError, match="positive"):
        mp5.kernel(bad)
