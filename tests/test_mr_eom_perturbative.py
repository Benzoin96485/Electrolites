"""Resolve the spin-flip and spectator permutation in Lechner et al. SI."""

import json

import numpy as np
import pytest
from pyscf import fci

from benchmarks.mr_eom import DATA, reference, roots
from electrolites import mr_eom
from electrolites._mr_eom_algebra import Algebra
from electrolites._mr_eom_steps import Transform


def _ion_hamiltonian(mc, attach):
    """Independent EKT in the full CAS(2,2) ion or attachment space.

    Apply the charged CAS Hamiltonian to actual removal or attachment
    vectors. No density-cumulant formulas or spatial EKT routine enter.
    """
    h, ecore = mc.get_h1eff()
    eri = mc.get_h2eff()
    ladder = fci.addons.cre_a if attach else fci.addons.des_a
    ne = (2, 1) if attach else (0, 1)
    h2 = fci.direct_spin1.absorb_h1e(h, eri, 2, ne, 0.5)
    basis = [ladder(mc.ci, 2, (1, 1), i) for i in range(2)]
    sigma = [fci.direct_spin1.contract_2e(h2, w, 2, ne) for w in basis]
    b, s = np.asarray(basis).reshape(2, 2), np.asarray(sigma).reshape(2, 2)
    metric = b @ b.T
    eig, unit = np.linalg.eigh(metric)
    assert eig.min() > 1e-6
    inv = (unit / np.sqrt(eig)) @ unit.T
    energy = inv @ ((mc.e_tot - ecore) * metric - b @ s.T) @ inv
    return -energy if attach else energy


def _linear_doubles(rhs, energies):
    """Solve directly in the original gauge, with no EKT eigenvectors."""
    den = np.zeros((16, 16))
    for axis, f in enumerate(energies):
        op = np.kron(np.kron(np.eye(2**axis), f), np.eye(2 ** (3 - axis)))
        den += op if axis >= 2 else -op
    return np.linalg.solve(den, rhs.ravel()).reshape(rhs.shape)


def test_ekt_mixed_amplitudes():
    rec = json.loads(DATA.read_text())["systems"]["H6"]
    mc = reference("H6", rec)
    # Exercise noncanonical active, inactive and virtual orbitals.
    rng = np.random.default_rng(13)
    q = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    mc.kernel(mc.mo_coeff @ np.kron(np.eye(3), q))
    e, h, w = mr_eom._integrals(mc, 0)
    g = Algebra(6, *mr_eom._ensemble(mc, h, w, 2, 4))
    km = g.normal([np.array([e]), g.one(h), g.two(w)])
    t = Transform(g, km, 2, 4)
    a, c, v = slice(2, 4), slice(0, 2), slice(4, 6)
    f = km[1][g.ia]
    ip, ea = _ion_hamiltonian(mc, False), _ion_hamiltonian(mc, True)
    ec, ev = f[c, c], f[v, v]
    hbar, step = t.solve(km, "T", False, 1e-10, 100)
    # SI Eqs. (1)-(2), active-inactive T2.
    np.testing.assert_allclose(
        step.two[v, v, a, c],
        _linear_doubles(w[v, v, a, c], (ev, ev, ip, ec)),
        rtol=0.0,
        atol=1e-11,
    )
    htilde = t.adjoint(hbar, step)
    _, s = t.solve(htilde, "SXD", False, 1e-10, 100)
    vertex = htilde[2][g.iab]
    # Both directions have the same EKT denominator after restoring the
    # occupied order. Each has its own numerator from the transformed H.
    x = _linear_doubles(vertex[v, a, a, c], (ev, ea, ip, ec))
    d = _linear_doubles(vertex[v, a, c, a], (ev, ea, ec, ip))
    np.testing.assert_allclose(s.two[v, a, a, c], x, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(s.two[v, a, c, a], d, rtol=0.0, atol=1e-11)
    assert abs(x - d.swapaxes(2, 3)).max() > 1e-3


@pytest.mark.parametrize("system", ["H5", "H5-B", "H5-C"])
def test_ccpt_sxd_printed_permutations(system):
    rec = json.loads(DATA.read_text())["systems"][system]
    mc = reference(system, rec)
    mag = rec["runs"]["SXD-CCPT"]["s_magnitudes"]
    r = mr_eom.kernel(mc, roots(system), level="SXD", ccpt=True)
    amp = r.steps[-1].two
    assert len(mag) == 16
    for i, w, j, a, v in mag:
        assert abs(abs(amp[a, w, i, j]) - v) <= 5.01e-7
    # ORCA 7 prints different magnitudes for the two mixed blocks.
    printed = {(i, j, a): v for i, w, j, a, v in mag}
    assert (
        max(abs(printed[2, i, a] - printed[i, 2, a]) for i in (0, 1) for a in (3, 4))
        > 1e-2
    )
