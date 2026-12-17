"""Fixed-orbital EE-ADC(2) with frozen core and virtuals against host PySCF."""
import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.adc import radc
import pytest

from electrolites import adc_population


def water(basis='sto-3g'):
    mol = gto.M(atom='O 0 0 0; H .03 .8 .62; H 0 -.82 .59', basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    return mf


def reference(mf, frozen, approx=False):
    adc = radc.RADC(mf, frozen=frozen)
    adc.method_type = 'ee'
    adc.compute_properties = True
    adc.approx_trans_moments = approx
    adc.conv_tol, adc.tol_residual, adc.max_cycle = 1e-11, 1e-7, 150
    adc.kernel(nroots=2)
    return adc


def verify(state):
    s = state.mol.intor_symmetric('int1e_ovlp')
    assert state.method == 'EE-ADC(2)'
    assert state.analyze()['density'] == 'fixed'
    with pytest.raises(NotImplementedError):
        state.ndo(relaxed=True)
    for d in (state.ground, state.excited):
        assert_allclose(d, d.transpose(0, 2, 1), atol=2e-12, rtol=0)
        assert_allclose(np.einsum('sij,ji->s', d, s), state.mol.nelec, atol=1e-10, rtol=0)
    assert_allclose(state.dm_0k, state.dm_k0.transpose(0, 2, 1), atol=1e-12)
    dip = np.einsum('sij,xji->x', state.dm_0k, state.mol.intor_symmetric('int1e_r', comp=3))
    assert_allclose(2/3 * state.excitation * np.dot(dip, dip), state.f, atol=1e-12, rtol=0)
    # ADC is Hermitian in its normalized singlet representation.
    for x, y in zip(state.nto('0k'), state.nto('k0')):
        assert_allclose(x, y, atol=2e-11)
    a, d = state.ndo().split()
    assert_allclose(a-d, (state.excited-state.ground).sum(axis=0), atol=2e-11)
    for p in ('mulliken', 'lowdin'):
        values = state.analyze()[p]
        assert_allclose(values['spin'], 0., atol=1e-12)
        assert_allclose(values['charges'].sum(), 0., atol=1e-10)


@pytest.mark.parametrize('frozen', [None, 1, [0, 6]])
def test_cpu(frozen):
    adc = reference(water(), frozen)
    before = adc._adc_es.U.copy()
    states = adc_population.solve(adc, (1, 0))
    assert np.array_equal(adc._adc_es.U, before)
    assert [s.index for s in states] == [1, 0]
    ground = adc.make_ref_rdm1(ao_repr=True)
    excited = adc.make_rdm1(ao_repr=True)
    for state in states:
        verify(state)
        assert_allclose(state.ground.sum(axis=0), ground, atol=1e-12, rtol=0)
        assert_allclose(state.excited.sum(axis=0), excited[state.index], atol=1e-12, rtol=0)


def test_invalid():
    mf = water()
    with pytest.raises(TypeError):
        adc_population.solve(mf)
    with pytest.raises(RuntimeError):
        adc_population.solve(radc.RADC(mf))
    with pytest.raises(ValueError, match='approx_trans_moments'):
        adc_population.solve(reference(mf, None, True))
    adc = reference(mf, None)
    for indices in ((), (True,), (0, 0), (2,), (-1,)):
        with pytest.raises(ValueError):
            adc_population.solve(adc, indices)
    es = adc._adc_es
    es.U[:, 0] += .02
    with pytest.raises(RuntimeError, match='residual'):
        adc_population.solve(adc)
    es.E[0] = es.E[1]
    with pytest.raises(ValueError, match='isolated'):
        adc_population.solve(adc)
    es.method_type = 'ip'
    with pytest.raises(NotImplementedError):
        adc_population.solve(adc)
