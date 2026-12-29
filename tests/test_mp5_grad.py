"""Analytic MP5 response to geometry and field for exact and fitted integrals."""

import numpy as np
import pytest
from pyscf import scf
from pyscf.data import nist

from electrolites import mp5
from test_mp5 import _reference


def _run(mol, fitted, dm0=None, field=None):
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if fitted:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    if field is not None:
        h = mf.get_hcore() + np.einsum("x,xij->ij", field, mol.intor_symmetric("int1e_r"))
        mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, dm0=dm0, max_cycle=200)
    assert mf.converged
    return mf


@pytest.mark.parametrize(
    "name,frozen,aux,fitted",
    [
        ("h2o", 0, None, False),
        ("nh2", 1, None, False),
        ("ch2", 0, None, False),
        ("h2o", 1, "cc-pvdz-ri", False),
        ("nh2", 1, "cc-pvdz-ri", True),
        ("beh", 2, None, False),
    ],
)
def test_response(name, frozen, aux, fitted):
    mf = _reference(name)
    mol = mf.mol
    if fitted:
        mf = _run(mol, True)
    opts = dict(frozen=frozen, auxbasis=aux)
    r = mp5.kernel(mf, gradient=True, **opts)
    assert r.converged and r.residual <= 1e-9
    np.testing.assert_allclose(
        np.einsum("sij,ji->s", r.dm1, mf.get_ovlp()), mol.nelec, atol=2e-10, rtol=0.0
    )
    assert abs(r.e_density - r.e_corr) < 2e-11
    assert abs(r.de.sum(axis=0)).max() < 1e-9
    assert abs(np.cross(mol.atom_coords(), r.de).sum(axis=0)).max() < 2e-7

    rng = np.random.default_rng(80)
    x = rng.normal(size=(mol.natm, 3))
    f = rng.normal(size=3)
    x, f = x / np.linalg.norm(x), f / np.linalg.norm(f)
    dm0 = mf.make_rdm1()

    def moved(h):
        m = mol.set_geom_(mol.atom_coords() + h * x, unit="Bohr", inplace=False)
        return mp5.kernel(_run(m, fitted, dm0), **opts).e_tot

    def polarized(h):
        m = _run(mol, fitted, dm0, h * f)
        nuclear = mol.atom_charges() @ mol.atom_coords() @ f
        return mp5.kernel(m, **opts).e_tot - h * nuclear

    for energy, exact, step in (
        (moved, np.vdot(r.de, x), 4e-3),
        (polarized, -r.dipole @ f / nist.AU2DEBYE, 8e-4),
    ):
        a, b = ((energy(h) - energy(-h)) / (2 * h) for h in (step, 2 * step))
        assert abs((4 * a - b) / 3 - exact) < 1e-7, (name, exact, a, b)


def test_density_only():
    mf = _reference("nh2")
    a = mp5.kernel(mf, frozen=1, density=True)
    b = mp5.kernel(mf, frozen=1, gradient=True)
    assert a.de is None and a.converged
    assert abs(a.e_tot - b.e_tot) < 1e-12
    np.testing.assert_allclose(a.dm1, b.dm1, atol=1e-12)
    np.testing.assert_allclose(a.dipole, b.dipole, atol=1e-12)


@pytest.mark.parametrize("spin", [2, -2])
def test_fully_polarized(spin):
    # A fully polarized reference retains same-spin correlation.
    from pyscf import gto

    mol = gto.M(atom="H 0 0 0; H 0 0 .81", spin=spin, basis="6-31g", verbose=0)
    mf = _run(mol, False)
    r = mp5.kernel(mf, gradient=True)
    assert abs(r.e_corr) > 1e-6 and r.converged
    assert abs(r.dm1[int(spin > 0)]).max() < 1e-14
    assert abs(r.e_corr - r.e_density) < 1e-12
    assert abs(r.de.sum(axis=0)).max() < 1e-10


@pytest.mark.parametrize("spin", [1, -1])
def test_one_electron(spin):
    from pyscf import gto

    mol = gto.M(atom="H 0 0 0", spin=spin, basis="6-31g", verbose=0)
    mf = _run(mol, False)
    r = mp5.kernel(mf, gradient=True)
    assert r.converged and r.e_corr == 0.0
    np.testing.assert_allclose(r.dm1, mf.make_rdm1(), atol=1e-13, rtol=0.0)
    assert abs(r.de).max() < 1e-11
