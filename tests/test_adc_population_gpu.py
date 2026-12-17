"""Compare independent GPU and PySCF EE-ADC(2) solves on two water bases."""
import sys

import numpy as np
from numpy.testing import assert_allclose
from pyscf import lib
from pyscf.adc import radc

from electrolites import adc_population
from test_adc_population import water, verify


def control(mf, frozen):
    adc = radc.RADC(mf, frozen=frozen)
    adc.method_type = 'ee'
    adc.compute_properties = True
    adc.approx_trans_moments = False
    adc.if_heri_eris = True
    adc.conv_tol, adc.tol_residual, adc.max_cycle = 1e-12, 1e-9, 150
    *_, eris = adc.kernel(nroots=2)
    es = adc._adc_es
    # The default Davidson linear-dependence cutoff can stall near 1e-7.
    action, diag = es.gen_matvec(eris=eris)
    conv, e, u = lib.davidson_nosym1(
        lambda xs: [action(v.copy()) for v in xs], list(es.U.T.copy()), diag,
        nroots=2, tol=adc.conv_tol, tol_residual=adc.tol_residual, lindep=1e-24,
        max_cycle=150, max_space=40, verbose=0)
    assert np.all(conv)
    es.E, es.U = e, np.asarray(u).T.copy()
    es.P, es.X = es.get_properties(2)
    for val, v in zip(es.E, es.U.T):
        assert np.linalg.norm(action(v.copy()) - val*v) < 2e-9
    return adc


def check(mf, frozen):
    from electrolites import adc_gpu
    ref = control(mf, frozen)
    es = ref._adc_es
    ground = ref.make_ref_rdm1(ao_repr=True)
    excited = ref.make_rdm1(ao_repr=True)
    adc = adc_gpu.RADC(mf, frozen=frozen, compute_properties=True, approx_trans_moments=False)
    adc.conv_tol, adc.tol_residual, adc.max_cycle = 1e-12, 1e-9, 150
    adc.kernel(nroots=2)
    before = adc._adc_es.U.copy()
    states = adc_population.solve(adc, (1, 0))
    assert np.array_equal(adc._adc_es.U, before)
    for state in states:
        i = state.index
        host = state.to_cpu()
        verify(host)
        pop = state.analyze()
        assert pop['backend'] == 'gpu'
        assert_allclose(pop['weight'], host.analyze()['weight'], atol=1e-11, rtol=0)
        c = es.mo_coeff
        td = np.sqrt(2.) * c @ es.X[i].T @ c.T
        got = host.dm_0k.sum(axis=0)
        if np.vdot(got, td) < 0:
            td = -td
        errors = (abs(host.excitation - es.E[i]), abs(host.f - es.P[i]),
                  abs(host.ground.sum(axis=0) - ground).max(),
                  abs(host.excited.sum(axis=0) - excited[i]).max(), abs(got - td).max())
        print('ADC', mf.mol.basis, frozen, i, *(float(x) for x in errors))
        assert max(errors) < 5e-8


if __name__ == '__main__':
    for basis in sys.argv[1:] or ['sto-3g', 'cc-pvdz']:
        mf = water(basis)
        for frozen in (None, 1, [0, mf.mol.nao-1]):
            check(mf, frozen)
    print('all passed')
