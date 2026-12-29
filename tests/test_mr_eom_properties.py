"""Bare MR-EOM observables and first-order spin-orbit state interaction."""

from dataclasses import replace
from functools import lru_cache
import json

import numpy as np
import pytest
from pyscf import gto, mcscf, scf
from pyscf.data.nist import HARTREE2WAVENUMBER

from benchmarks import mr_eom_properties as replay
from electrolites import mr_eom
from electrolites.isc.soc import soc_matrix


@lru_cache(maxsize=None)
def _case(tag):
    rec = json.loads(replay.DATA.read_text())["runs"][tag]
    return replay.solve(tag, rec), rec


@pytest.mark.parametrize("tag", replay.CASES)
def test_property_archive(tag):
    r, rec = _case(tag)
    delta = replay.differences(r, rec)
    if "_T_" in tag:
        assert delta["E"] < 5e-9
        assert delta["dip"] < 1e-7
        assert max(delta["d"], delta["m"]) < 5.1e-6
        assert delta["f"] < 2e-9
        assert delta["R"] < 5e-5
        assert delta["levels"] < 2e-4
    else:
        # The iterative SXD residual and subsequent transformed Hamiltonian
        # conventions do not yet coincide across the two implementations.
        assert delta["E"] < 1.1e-5
        assert delta["dip"] < 4e-4
        assert max(delta["d"], delta["m"]) < 6e-5
        assert delta["f"] < 6e-5
        assert delta["R"] < 1.2e-4
        assert delta["levels"] < 2.2
    assert delta["SOC"] < 7.1e-4


def _removed(state, n):
    """Sparse rows of annihilator images without the full-CI embedding."""
    rows = {}
    for code, amplitude in zip(state.codes, state.coefficients):
        code = int(code)
        for p in range(2 * n):
            if code & (1 << p):
                row = rows.setdefault(code ^ (1 << p), np.zeros(2 * n))
                row[p] = amplitude * (-1) ** (code & ((1 << p) - 1)).bit_count()
    return rows


def test_bare_ao_and_transition_density():
    r, _ = _case("CH4_T_CCPT")
    n = len(r.h1)
    assert r.frozen == 2
    overlap = r.mol.intor_symmetric("int1e_ovlp")
    c = r.mo_coeff[:, r.frozen :]
    f = r.mo_coeff[:, : r.frozen]
    rows = [_removed(state, n) for state in r.states]
    for i, j in np.ndindex(4, 4):
        d = np.zeros((2 * n, 2 * n))
        for code in rows[i].keys() & rows[j].keys():
            d += np.outer(rows[i][code], rows[j][code])
        mo = d[:n, :n] + d[n:, n:]
        ao = c @ mo @ c.T + (2 * f @ f.T if i == j else 0.0)
        np.testing.assert_allclose(mr_eom.density(r, i, j), mo, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(
            mr_eom.density(r, i, j, ao=True), ao, atol=1e-13, rtol=0.0
        )
        np.testing.assert_allclose(
            np.trace(ao @ overlap),
            r.mol.nelectron if i == j else 0.0,
            atol=1e-10,
            rtol=0.0,
        )


@pytest.mark.parametrize("tag", ["CH4_T_CCPT", "CH3_T_CCPT"])
def test_spin_components_and_density_choice(tag):
    r, rec = _case(tag)
    z = mr_eom.state_interaction(r)
    # Independently sum over explicit S_- descendants and every pair
    # of spin indices. QDPT itself uses only highest-weight states.
    direct = np.block([[soc_matrix(a, b, z.z_act) for b in z.states] for a in z.states])
    np.testing.assert_allclose(direct, z.soc * HARTREE2WAVENUMBER, rtol=0.0, atol=1e-10)
    eig = np.sort(np.repeat(r.e_tot, [int(2 * x.spin + 1) for x in r.states]))
    assert abs(z.energies.sum() - eig.sum()) < 1e-10
    if tag.startswith("CH3"):
        np.testing.assert_allclose(
            z.energies[::2], z.energies[1::2], rtol=0.0, atol=1e-12
        )
    np.testing.assert_allclose(
        z.density, mr_eom.density(r, 0, ao=True), rtol=0.0, atol=1e-14
    )
    # Same state vectors and spin-free energies, only the SOMF density changes.
    average = sum(mr_eom.density(r, i, ao=True) for i in range(4)) / 4
    other = mr_eom.state_interaction(r, density_ao=average)
    maximum = max(abs(x + 1j * y) for *_, x, y in rec["soc_cm"])
    assert abs(abs(z.soc).max() * HARTREE2WAVENUMBER - maximum) < 7.1e-4
    assert abs(abs(other.soc).max() * HARTREE2WAVENUMBER - maximum) > 0.01
    mu = z.dipole()
    np.testing.assert_allclose(mu, mu.conj().transpose(0, 2, 1), atol=1e-12, rtol=0.0)


def test_moments_phases_and_origin():
    r, rec = _case("CH4_T_CCPT")
    p = mr_eom.properties(r)
    q = mr_eom.properties(r, origin="charge")
    np.testing.assert_allclose(p.state_dipoles, q.state_dipoles, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(p.electric, q.electric, rtol=0.0, atol=1e-12)
    assert abs(p.rotatory_strength_cgs - q.rotatory_strength_cgs).max() > 0.1
    # Test a rounded conversion factor separately from the physical
    # constant used in production. This is only a numerical diagnostic.
    np.testing.assert_allclose(
        p.rotatory_strength[:2] * 471.45,
        np.array(rec["cd"])[:, 0],
        atol=5.1e-6,
        rtol=0.0,
    )
    a, b, c, d = r.states
    trial = replace(r, states=(d, a, replace(b, coefficients=-b.coefficients), c))
    new = mr_eom.properties(trial)
    assert new.initial == 1
    np.testing.assert_array_equal(new.final, [0, 2, 3])
    np.testing.assert_allclose(new.electric[1], -p.electric[0], atol=1e-12)
    np.testing.assert_allclose(new.magnetic_imag[1], -p.magnetic_imag[0], atol=1e-12)
    np.testing.assert_allclose(
        new.rotatory_strength[1:], p.rotatory_strength[:2], atol=1e-12
    )
    np.testing.assert_allclose(
        new.oscillator_strength[1:], p.oscillator_strength[:2], atol=1e-12
    )
    empty = mr_eom.properties(r, initial=int(r.e_tot.argmax()))
    assert empty.electric.shape == (0, 3)
    assert not empty.oscillator_strength.size


def test_charged_origin_and_checks():
    m = gto.M(
        atom="H 0 0 0; H 0 0 1.6",
        charge=1,
        spin=1,
        unit="Bohr",
        basis="sto-3g",
        verbose=0,
    )
    mc = mcscf.CASCI(scf.RHF(m).run(), 2, 1).run()
    r = mr_eom.kernel(mc, {0.5: 2})
    a = mr_eom.properties(r, origin=(0, 0, 0))
    point = np.array([0.2, -0.1, 1.2])
    b = mr_eom.properties(r, origin=point)
    np.testing.assert_allclose(a.state_dipoles - point, b.state_dipoles, atol=1e-12)
    np.testing.assert_allclose(a.electric, b.electric, atol=1e-12)
    for i in (-1, 2, True, 1.1):
        with pytest.raises(ValueError):
            mr_eom.density(r, i)
        with pytest.raises(ValueError):
            mr_eom.properties(r, initial=i)
    for origin in ("invalid", [0, 1, np.nan], np.zeros(3, dtype=complex)):
        with pytest.raises(ValueError):
            mr_eom.properties(r, origin=origin)
    with pytest.raises(MemoryError):
        mr_eom.state_interaction(replace(r, max_memory=1e-6))
