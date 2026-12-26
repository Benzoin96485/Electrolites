"""Spin-adapted CIS selection vs explicit Slater determinants and RDMs."""

import copy
from dataclasses import replace

import numpy as np
import pytest
from pyscf import dft, fci, gto, scf

from benchmarks import mr_eom_cis as bench, mr_eom_water_fci as water
from electrolites import mr_eom
from electrolites import _mr_eom_cis as cis


@pytest.fixture(scope="module")
def anchor():
    return water.reference("6-31G")


@pytest.fixture(scope="module")
def selection(anchor):
    return mr_eom.cis_orbitals(anchor, bench.SPECTRUM, frozen=1)


@pytest.mark.parametrize("rotate", [False, True])
def test_determinants(anchor, rotate):
    # Includes the frozen oxygen 1s and a noncanonical occupied-virtual
    # Fock block. MS=1 spin-flip determinants give an independent triplet.
    x = mr_eom.cis_orbitals(anchor, {1: 1, 0: 3}, frozen=1, occupied=rotate)
    constant, h, eri = water.integrals(anchor)
    n = len(h)
    d = np.zeros_like(h)
    states = {}
    for s, parity in enumerate(["even", "ms1"]):
        ne = (4 + s, 4 - s)
        vec = states[s] = water._initial(h, eri, parity, bench.SPECTRUM[s])
        for psi, e in zip(vec, x.energies[s], strict=True):
            energy = fci.direct_spin1.energy(h, eri, psi, n, ne) + constant
            assert energy == pytest.approx(e, abs=2e-11)
            d += fci.direct_spin1.make_rdm1(psi, n, ne) * 0.25
    np.testing.assert_allclose(x.virtual_density, d[4:, 4:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        x.hole_density, 2 * np.eye(4) - d[:4, :4], atol=1e-12, rtol=0
    )
    assert np.trace(x.hole_density) == pytest.approx(np.trace(x.virtual_density))
    np.testing.assert_allclose(
        x.rotation.T @ d[4:, 4:] @ x.rotation,
        np.diag(x.occupations),
        atol=1e-12,
        rtol=0,
    )
    assert np.all(np.diff(x.occupations) <= 0)
    if rotate:
        v = x.occupied_rotation
        np.testing.assert_array_equal(x.mo_coeff[:, :1], anchor.mo_coeff[:, :1])
        np.testing.assert_allclose(
            v.T @ x.hole_density @ v, np.diag(x.holes), atol=1e-12, rtol=0
        )
        assert np.all(np.diff(x.holes) >= 0)
    else:
        np.testing.assert_array_equal(x.mo_coeff[:, :5], anchor.mo_coeff[:, :5])
        assert x.holes is x.occupied_rotation is None
    np.testing.assert_allclose(
        x.mo_coeff.T @ anchor.mol.intor_symmetric("int1e_ovlp") @ x.mo_coeff,
        np.eye(n + 1),
        atol=1e-9,
        rtol=0,
    )
    for window in ((2, 2), (3, 2), (4, 4), (5, 4)):
        w = x.cas_weights(*window)
        projected = bench.weights(
            x.rotation, window, 4, bench.SPECTRUM, states, x.occupied_rotation
        )
        np.testing.assert_allclose(np.r_[w[0], w[1]], projected, atol=1e-11, rtol=0)


def test_orbital_invariance(anchor):
    rng = np.random.default_rng(5921)
    other = copy.copy(anchor)
    other.mo_coeff = anchor.mo_coeff.copy()
    for block in [slice(1, 5), slice(5, None)]:
        coeff = other.mo_coeff[:, block]
        k = coeff.shape[1]
        other.mo_coeff[:, block] = coeff @ np.linalg.qr(rng.normal(size=(k, k)))[0]
    a, b = [
        mr_eom.cis_orbitals(m, bench.SPECTRUM, frozen=1, occupied=True)
        for m in (anchor, other)
    ]
    for s in bench.SPECTRUM:
        np.testing.assert_allclose(a.energies[s], b.energies[s], atol=2e-11, rtol=0)
    for block in [slice(3, 5), slice(5, 7)]:
        ac, bc = a.mo_coeff[:, block], b.mo_coeff[:, block]
        np.testing.assert_allclose(ac @ ac.T, bc @ bc.T, atol=1e-9, rtol=0)


def test_rhf_nontrivial_orbitals():
    m = bench.rhf("CH2O")
    c = m.mo_coeff.copy()
    x = mr_eom.cis_orbitals(m, bench.SPECTRUM, frozen=2)
    assert x.energies[0][0] == pytest.approx(m.e_tot, abs=1e-10)
    assert x.cas_weights(4, 4)[0][2] < 1e-10
    assert x.cas_weights(4, 6)[0][2] > 0.98
    y = mr_eom.cis_orbitals(m, bench.SPECTRUM, frozen=2, occupied=True)
    assert y.cas_weights(4, 4)[0][2] > 0.99
    np.testing.assert_array_equal(m.mo_coeff, c)


@pytest.mark.parametrize("roots", [None, {0: 1}, {0: 2}, {1: 1}])
def test_ensemble(selection, roots):
    mc = selection.casci(4, 4, roots=roots)
    assert mc.ncore == 3
    assert mc.nelecas == (2, 2)
    np.testing.assert_allclose(mc.mo_coeff, selection.mo_coeff)
    count = sum((roots or bench.SPECTRUM).values())
    np.testing.assert_allclose(getattr(mc, "weights", [1.0]), np.full(count, 1 / count))
    assert mc.e_tot == pytest.approx(np.mean(getattr(mc, "e_states", [mc.e_tot])))
    out = mr_eom.kernel(mc, {0: 1}, frozen=1, level="T", ccpt=True, excitations=())
    assert out.e_tot.shape == (1,)


def test_reference_changes_water_spectrum(selection):
    small = selection.casci(4, 4)
    out = mr_eom.kernel(
        small,
        bench.SPECTRUM,
        frozen=1,
        tol=1e-9,
        max_cycle=120,
        algebra="spatial",
        diis_space=45,
    )
    ref = np.r_[
        water.load("6-31G", "even")["energy"], water.load("6-31G", "ms1")["energy"][0]
    ]
    err = 1000 * (out.e_tot - ref)
    np.testing.assert_allclose(
        err, [-0.201146, -2.658217, -1.690274, -1.382483], atol=1e-5, rtol=0
    )
    assert min(state.ref_weight for state in out.states) > 0.96


def test_ties(selection):
    hf = bench.rhf("HF")
    # Both components of each perpendicular pi pair are required.
    with pytest.raises(ValueError, match="splits a degeneracy"):
        mr_eom.cis_orbitals(hf, {0: 2}, frozen=1)
    natural = mr_eom.cis_orbitals(hf, {0: 3, 1: 2}, frozen=1, occupied=True)
    with pytest.raises(ValueError, match="hole weights"):
        natural.casci(2, 2)
    assert min(natural.cas_weights(3, 4)[1]) > 0.9
    tied = replace(selection, occupations=np.array([0.5, 0.25, 0.25]))
    with pytest.raises(ValueError, match="degenerate CIS occupations"):
        tied.casci(4, 4)
    e, u = cis._rotate(np.diag([0.5, 0.0, 0.0]), np.diag([0.0, 0.4, 0.1]))
    np.testing.assert_array_equal(e, [0.5, 0, 0])
    np.testing.assert_array_equal(abs(u), np.eye(3)[:, [0, 2, 1]])


def test_guards(anchor, selection, monkeypatch):
    for roots in ({}, {0: 0}, {1: False}, {2: 1}, {0.5: 1}, {False: 1}, {0: 34}):
        with pytest.raises(ValueError):
            mr_eom.cis_orbitals(anchor, roots, frozen=1)
    for frozen in [5, 1.5, -1, True]:
        with pytest.raises(ValueError):
            mr_eom.cis_orbitals(anchor, {0: 2}, frozen=frozen)
    for k, ne in [(0, 0), (4, 3), (9, 4), (2, 4), (3, False), (6, 10)]:
        with pytest.raises(ValueError):
            selection.casci(k, ne)
    with pytest.raises(ValueError, match="configurations"):
        selection.casci(2, 2, roots={1: 2})
    with pytest.raises(ValueError, match="configurations"):
        selection.casci(2, 2, roots={0: 4})
    with pytest.raises(ValueError, match="boolean"):
        mr_eom.cis_orbitals(anchor, {0: 2}, occupied="yes")
    with pytest.raises(MemoryError, match="CASCI array budget"):
        replace(selection, _memory=0.0001).casci(4, 4)
    tiny = copy.copy(anchor)
    tiny.max_memory = 1e-4
    monkeypatch.setattr(scf.hf, "get_jk", lambda *a: pytest.fail("called J/K"))
    with pytest.raises(MemoryError, match="CIS array budget"):
        mr_eom.cis_orbitals(tiny, {1: 1})


def test_closed_shell_only():
    h = gto.M(atom="H 0 0 0", spin=1, verbose=0)
    with pytest.raises(NotImplementedError, match="closed-shell"):
        mr_eom.cis_orbitals(scf.ROHF(h), {1: 1})
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol)
    for bad in (scf.UHF(mol), dft.RKS(mol)):
        with pytest.raises(NotImplementedError, match="RHF"):
            mr_eom.cis_orbitals(bad, {1: 1})
    with pytest.raises(ValueError, match="Converge"):
        mr_eom.cis_orbitals(mf, {0: 2})
    mf.kernel()
    with pytest.raises(ValueError, match="no virtual weight"):
        mr_eom.cis_orbitals(mf, {0: 1})
    sel = mr_eom.cis_orbitals(mf, {0: 2, 1: 1})
    assert sel.occupations[0] == pytest.approx(2 / 3)
    assert sel.cas_weights(2, 2)[1][0] == pytest.approx(1)
    mf.mo_occ[:] = 1
    with pytest.raises(ValueError, match="occupied prefix"):
        mr_eom.cis_orbitals(mf, {0: 2})
