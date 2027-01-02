"""Analytic nuclear and mixed RHF local MP2 response."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks import dlpno_mp2_nuclear as bench
from electrolites import dlpno_field
from electrolites.dlpno._second_integrals import Interactions


def test_complete_ir():
    err = bench.complete(fitted='J')
    assert err['frequency'] < 2.e-6
    assert err['ir_intensity'] < 2.e-6
    assert max(err[k] for k in ('hessian', 'gradient', 'apt', 'dipole', 'polarizability')) < 1.e-8


@pytest.mark.parametrize('case', bench.field.CASES)
def test_joint_field_and_geometry(case):
    errors, h = bench.displaced(case)
    assert errors[:, 0].max() < 1.e-8
    assert errors[:-1, 1:].max() < 5.e-8
    assert errors[-1, 1:].max() < 2.e-6
    assert abs(h.total[0, 1]) > 100*errors[:, 2].sum()
    assert h.diagnostics[0]['localization']['scaled_curvature'] > 0.
    if case == 'distant':
        assert abs(h.components['dipole'][0, 1]) > 1.e-9
    if case == 'eliminated':
        assert abs(h.components['sc_lmp2'][0, 1]) > 1.e-5


def test_rij_gradient():
    # An RI-J reference differentiated using fitted K as well misses this
    # projected curvature by 1.62e-5 Eh/bohr².
    assert bench.displaced(fitted='J', gradients=True) < 1.e-8
    mf = bench.field.system(basis='sto-3g', fitted='J')
    d = bench.local(mf, bench.field.TRUNC)
    direct = d.nuc_grad_method(level='mp2').kernel()
    adjoint = d.nuc_grad_method(method='adjoint', level='mp2').kernel()
    assert_allclose(direct, adjoint, atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('fit', [True, False])
def test_translation_sum_and_isotopes(fit):
    # For a charged molecule a rigid translation changes the dipole by
    # Q times the displacement. No translation can change the energy.
    mol = gto.M(atom='He 0 0 0; H 0 0 .86', charge=1, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    if fit:
        mf = mf.density_fit(auxbasis='weigend')
    mf.run(conv_tol=1.e-13)
    d = bench.field.solve(mf, bench.field.FULL, frozen=False)
    z = dlpno_field.infrared(d, mass=[4., 2.])
    assert_allclose(z['apt'].sum(axis=0), np.eye(3), rtol=0., atol=2.e-8)
    assert_allclose(z['gradient'].sum(axis=0), 0., rtol=0., atol=1.e-9)
    assert_allclose(z['hessian'].sum(axis=0), 0., rtol=0., atol=2.e-8)
    assert len(z['frequency']) == 1
    assert (z['ir_intensity'] > 0).all()
    assert_allclose(-z['polarizability'], dlpno_field.hessian(d).total, atol=1.e-9, rtol=0.)
    single = dlpno_field.nuclear_hessian(d)
    assert_allclose(single.total, z['response'].total[:6, :6], atol=1.e-9, rtol=0.)


def test_guards():
    mf = bench.field.system(basis='sto-3g')
    d = bench.field.solve(mf, bench.field.TRUNC)
    v = bench.DISPLACEMENT
    for args in (dict(directions=[]), dict(directions=v[:, 0]), dict(directions=v+1j),
                 dict(fields=np.ones((3, 3))), dict(directions=np.full_like(v, np.nan))):
        with pytest.raises(ValueError):
            dlpno_field.nuclear_hessian(d, **args)
    mf.max_memory = 0
    with pytest.raises(MemoryError):
        Interactions(mf, d.auxmol)


def test_gpu_dense_driver():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.is_available():
            pytest.skip('device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('device required')
    from electrolites.dlpno_mp2 import DLPNO_MP2
    mf = bench.field.system(atom='H 0 0 0; H 0 0 .78', basis='sto-3g')
    job = DLPNO_MP2(mf, auxbasis=bench.field.AUX, **bench.field.FULL, **bench.field.COMMON)
    h = job.hessian(backend='cupy')
    ref = bench.field.solve(mf, bench.field.FULL)
    z = dlpno_field.nuclear_hessian(ref)
    assert_allclose(h, z.total.reshape(2, 3, 2, 3).transpose(0, 2, 1, 3), rtol=0., atol=2.e-8)
    errors, _ = bench.displaced(backend='cupy', fitted=True)
    assert errors[:-1, 1].max() < 1.e-7
