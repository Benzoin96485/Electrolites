"""Open-shell local MP2 force constants and harmonic IR."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks import dlpno_ump2_nuclear as bench
from electrolites import dlpno_field
from electrolites.dlpno_ump2 import DLPNO_UMP2, tighten


@pytest.mark.parametrize('case', bench.CASES)
def test_displaced(case):
    error, z = bench.direction(case)
    assert max(error[k] for k in ('gradient', 'dipole')) < 1.e-8
    assert error['hessian'] < 1.e-7
    assert error['mixed'] < 3.e-7
    assert error['spin'] < 1.e-7
    assert error['energy'] < 2.e-6
    if case == 'distant':
        for spin in ('aa', 'bb', 'ab'):
            assert abs(z.components[spin+'.dipole'][0, 1]) > 1.e-10
    assert abs(z.total[0, 1]) > .05


def test_closed_shell():
    errors = bench.closed()
    assert max(errors.values()) < 1.e-7


def ion(fit):
    atom = 'H 0 0 0; He 0 0 1; H .4 .2 1.5'
    mol = gto.M(atom=atom, spin=1, charge=1, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol)
    if fit:
        mf = mf.density_fit(auxbasis='weigend', only_dfj=fit == 'J')
    mf.run(conv_tol=1.e-12)
    return DLPNO_UMP2(tighten(mf), auxbasis=bench.field.AUX, frozen_core=False,
                       **bench.field.TIGHT)


@pytest.mark.parametrize('fit', [None, 'J', 'JK'])
def test_translation(fit):
    mp = ion(fit)
    result = mp.infrared(mass=[1., 4., 2.])
    assert_allclose(result['apt'].sum(axis=0), np.eye(3), atol=1.e-8)
    assert_allclose(result['hessian'].sum(axis=0), 0., atol=1.e-8)
    assert_allclose(result['polarizability'], mp.analytic_polarizability(), atol=1.e-8)
    assert_allclose(result['gradient'][[2, 0]], mp.nuc_grad_method().kernel([2, 0]), atol=1.e-8)
    assert_allclose(result['dipole'], mp.dipole(), atol=1.e-8)
    assert (result['ir_intensity'] > 0).all()


def test_one_electron():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.1', spin=1, charge=1, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).density_fit(auxbasis='weigend', only_dfj=True).run()
    mp = DLPNO_UMP2(mf, auxbasis=bench.field.AUX)
    result = mp.infrared()
    assert_allclose(result['apt'].sum(axis=0), np.eye(3), atol=1.e-9)
    assert result['ir_intensity'][0] < 1.e-15
    assert_allclose(mp.hessian(), result['hessian'], atol=1.e-10)


def test_guards():
    mp = ion(None)
    with pytest.raises(ValueError, match='electric field'):
        dlpno_field.nuclear_hessian(mp, fields=np.zeros((2, 3)))
    h = mp.mf.get_hcore()
    mp.mf.get_hcore = lambda *args: h+np.eye(len(h))
    with pytest.raises(NotImplementedError, match='bare'):
        mp.hessian()


def test_gpu():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.is_available():
            pytest.skip('device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('device required')
    error, z = bench.direction('core', backend='cupy')
    assert max(error[k] for k in ('hessian', 'mixed', 'spin')) < 8.e-8
    mp = ion('JK')
    v = bench.DISPLACEMENT
    a = dlpno_field.nuclear_hessian(mp, [v, v[::-1]])
    b = dlpno_field.nuclear_hessian(mp, [v, v[::-1]], backend='cupy')
    mp.gpu_memory = 1.e-4
    with pytest.raises(MemoryError, match='three-centre'):
        dlpno_field.nuclear_hessian(mp, v, backend='cupy')
    for k in a.components:
        assert_allclose(a.components[k], b.components[k], atol=1.e-9, rtol=0.)
