"""Fitted FIC-MRCI, DDCI3 and related functionals on one CAS root."""
from copy import copy
from functools import partial

import pytest
from numpy.testing import assert_allclose
from pyscf import df, fci, gto, mcscf, scf

from benchmarks.caspt2k_ri import four_index, molecule
from benchmarks.fic_mrci_ri import CASES, METHODS, Control
from benchmarks.fic_nevpt_relax import canonical
from electrolites.fic_mrci import fic_ddci3, fic_mrci


@pytest.mark.parametrize('name, method', list(zip(CASES, METHODS)))
def test_dense_energies_and_densities(name, method):
    mc = molecule(name)
    c = Control(mc, **CASES[name])
    r, err = c.check(method)
    assert abs(err[:2]).max() < 1.e-10
    assert abs(err[2:]).max() < 1.e-8
    assert r.class_dimensions['H'] == (0 if method == 'ddci3' else c.dims['H'])
    occ, mo = r.natural_orbitals()
    assert abs(occ.sum()-mc.mol.nelectron) < 1.e-9
    assert_allclose((mo*occ) @ mo.T, r.make_rdm1(True), atol=1.e-10, rtol=0.)


def test_fit_with_truncated_metric(monkeypatch):
    monkeypatch.setattr(df.incore, 'cholesky_eri',
                        partial(df.incore.cholesky_eri, decompose_j2c='eig', lindep=.005))
    mc = molecule('beh2')
    assert mc.with_df.get_naoaux() == mc.with_df.auxmol.nao-1
    _, err = Control(mc, nfrozen=1).check('mrci', target='lowest')
    assert max(err) < 1.e-8


def test_two_electrons():
    mol = gto.M(atom='H 0 0 0; H 0 0 .82', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend').run(conv_tol=1.e-13)
    mc = mcscf.CASCI(mf, 1, 2).run()
    mo, aux = mc.mo_coeff, mc.with_df.auxmol
    b = df.incore.aux_e2(mol, aux).transpose(2, 0, 1)
    g = four_index(mo.T @ b @ mo, aux.intor('int2c2e', hermi=1), aux.nao)
    e, ci = fci.direct_spin0.kernel(mo.T @ mc.get_hcore() @ mo, g, mol.nao, 2)
    dm = mo @ fci.direct_spin0.make_rdm1(ci, mol.nao, 2) @ mo.T
    # All excitations are included. No inactive core exists to excite from.
    for solver in (fic_mrci, fic_ddci3):
        r = solver(mc, density_fit=mc.with_df, conv_tol=1.e-10)
        assert abs(r.e_tot-mol.energy_nuc()-e) < 1.e-10
        assert_allclose(r.make_rdm1(True), dm, atol=1.e-9, rtol=0.)


def test_full_cas():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).density_fit(auxbasis='weigend').run(), 2, 2).run()
    for method in METHODS:
        r = fic_mrci(mc, method, density_fit=mc.with_df)
        assert r.converged and r.c0 == 1. and r.e_corr == 0. and r.dimension == 0
        assert abs(r.e_tot-mc.e_tot) < 1.e-10


def test_mixed_fits():
    mc = molecule('beh2')
    for solver in (fic_mrci, fic_ddci3):
        with pytest.raises(ValueError, match='density-fitted'):
            solver(mc)
        with pytest.raises(ValueError, match='density_fit=mc.with_df'):
            solver(mc, density_fit=copy(mc.with_df))
        with pytest.raises(NotImplementedError, match='exact'):
            solver(canonical(), density_fit=mc.with_df)
    mc._scf.only_dfj = True
    with pytest.raises(NotImplementedError, match='exchange'):
        fic_mrci(mc, density_fit=mc.with_df)


@pytest.mark.parametrize('name, method', [('water', 'mrci'), ('beh2', 'ddci3'), ('nh2', 'aqcc')])
def test_gpu(name, method):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    c = Control(molecule(name), **CASES[name])
    r, err = c.check(method, 'gpu')
    assert isinstance(r._x, cp.ndarray)
    assert abs(err[:2]).max() < 1.e-9
    assert abs(err[2:]).max() < 1.e-8
