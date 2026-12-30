"""CPU-only tests for the DF-ADC controls and correlation fit selection."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, gto, lib, scf

pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.adc_df import JK, RI, ao_fit, reference, small_controls  # noqa: E402


def test_coulomb_fit():
    mf = reference()
    eri = ao_fit(mf.mol)
    b = lib.unpack_tril(df.incore.cholesky_eri(mf.mol, auxbasis=RI))
    assert_allclose(eri, np.einsum('Ppq,Prs->pqrs', b, b), atol=2.e-12, rtol=0.)
    assert abs(eri-mf.mol.intor('int2e', aosym='s1')).max() > 1.e-5


def test_complete_auxiliary_space():
    # A product of two uncontracted same-center s Gaussians has exponent
    # a+b. These three auxiliaries span all four AO products exactly.
    mol = gto.M(atom='He 0 0 0', basis=[[0, [2., 1.]], [0, [.4, 1.]]], verbose=0)
    aux = [[0, [4., 1.]], [0, [2.4, 1.]], [0, [.8, 1.]]]
    assert_allclose(ao_fit(mol, aux), mol.intor('int2e', aosym='s1'),
                    atol=3.e-14, rtol=0.)


def test_independent_vs_cpu_df():
    records = list(small_controls())
    assert len(records) == 6
    for row in records:
        delta = row['errors']
        assert delta['mp2'] < 1.e-11 and delta['energy'] < 1.e-10, row
        assert delta['strength'] < 1.e-8 and delta['transition'] < 2.e-7, row


def test_separate_fit_selection():
    pytest.importorskip('cupy')
    from electrolites.adc_gpu import RADC, UADC
    from electrolites.uadc_cvs import CVSIP
    from electrolites.uadc_xas import CVSEE

    uhf = scf.UHF(reference().mol).density_fit(JK).run()
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    rhf = scf.RHF(mol).density_fit(JK).run()
    for solver in (UADC(uhf), CVSIP(uhf, ncvs=1), CVSEE(uhf, ncvs=1), RADC(rhf)):
        assert solver.with_df is None
        assert solver.density_fit() is solver
        assert solver.with_df.auxbasis == df.make_auxbasis(solver.mol, mp2fit=True)
        assert solver._scf.with_df.auxbasis == JK
        assert solver.density_fit(RI).with_df.auxbasis == RI
        with pytest.raises(NotImplementedError, match='prebuilt'):
            solver.density_fit(with_df=solver._scf.with_df)
        for bad in (True, 1, '', [], {}):
            with pytest.raises(ValueError, match='basis'):
                solver.density_fit(bad)
        solver.with_df = solver._scf.with_df
        with pytest.raises(NotImplementedError, match='density_fit'):
            solver.kernel()


def test_invalid_rhf_inputs():
    pytest.importorskip('cupy')
    from electrolites.adc_gpu import RADC

    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    solver = RADC(scf.RHF(mol).run())
    with pytest.raises(RuntimeError, match='kernel'):
        solver.compute_dyson_mo()
    solver.density_fit(RI)
    for n in (0, 3, True, 1.5, None):
        with pytest.raises(ValueError, match='nroots'):
            solver.kernel(nroots=n)
    solver.approx_trans_moments = 'True'
    with pytest.raises(ValueError, match='booleans'):
        solver.kernel()
    solver.approx_trans_moments = None
    solver.mo_energy = np.array([0., 0.])
    with pytest.raises(ValueError, match='gap'):
        solver.kernel()
    solver.mo_energy = solver._scf.mo_energy
    solver.mo_occ = np.array([1., 1.])
    with pytest.raises(ValueError, match='occupied-first'):
        solver.kernel()
