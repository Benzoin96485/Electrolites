"""CPU control for the direct-K / fitted-J MP2 gradient benchmark."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.mp import dfmp2_native, dfump2_native

from benchmarks.mp2_rij_gradient import (
    PAIR, REFS, correlation, direction, exchange_error, molecule, numerical, reference,
)


@pytest.mark.parametrize('kind', REFS)
def test_orbitals_and_independent_slopes(kind):
    m = molecule(kind)
    mf = reference(m, kind, 'j', 'b3lyp')
    matrix = np.einsum('x,xpq->pq', [.53, -.72, .28], m.intor('int1e_r', 3))
    hf, corr, density = numerical(mf, kind, 'j', 'b3lyp', 1, 1.2, 1/3, .0008, matrix)
    # The CPU driver branches on only_dfj, allowing a check independent
    # of GPU4PySCF and of the analytic MP2 gradient.
    g = mf.nuc_grad_method().kernel()
    assert_allclose(hf, np.vdot(direction(m), g), rtol=0., atol=1.e-8)
    assert abs(corr) > 1.e-4 and abs(density) > 1.e-3
    if kind in ('UHF', 'RHF'):
        cls = dfump2_native.SCSDFUMP2 if kind == 'UHF' else dfmp2_native.SCSDFRMP2
        pt = cls(mf, frozen=1, auxbasis=PAIR)
        pt.kernel()
        assert_allclose(correlation(mf, 1, 1.2, 1/3), pt.e_corr, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('kind', ['RHF', 'UHF'])
def test_fixed_density_exchange_diagnostic(kind):
    m = molecule(kind)
    mf = reference(m, kind, 'j', None)
    ref = mf.nuc_grad_method().kernel()
    # Keep the orbitals fixed and replace only the derivative of K.
    wrong = mf.copy()
    wrong.only_dfj = False
    delta = np.vdot(wrong.nuc_grad_method().kernel()-ref, direction(m))
    r = exchange_error(kind)
    assert_allclose(delta, r['scf'], atol=1.e-9, rtol=0.)
    assert abs(r['corr']) > 5.e-7
    assert abs(r['total']) > 1.e-6
