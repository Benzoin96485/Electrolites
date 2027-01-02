"""Local UKS MP2 orbital, spin and XC response."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import dlpno_uks_second as bench, dlpno_ump2_second as uhf
from electrolites.dlpno_ump2 import DLPNO_UMP2


@pytest.mark.parametrize('case', ['nh2', 'water', 'sih2'])
def test_complete_double_hybrid(case):
    assert max(bench.complete(case)) < 1.e-8


@pytest.mark.parametrize('xc,fit', [('lda,vwn', None), ('pbe', None), ('pbe0', 'J'),
                                    ('tpssh', 'JK'), ('cam-b3lyp', None), ('r2scan', None)])
def test_full_space(xc, fit):
    assert max(uhf.canonical(xc=xc, fit=fit, grid=0, scaled=True)) < 1.e-8


@pytest.mark.parametrize('xc,fit', [('pbe0', 'J'), ('tpssh', None)])
def test_mixed_spin(xc, fit):
    z, g, h = bench.spin_fields(xc=xc, fit=fit)
    assert abs(z.total[0, 1]) > 1.e-3
    assert g < 1.e-8
    assert h < 2.e-7
    assert z.diagnostics[0]['xc']['kxc_max'] > 1.e-4


def test_distant_pair():
    mp = uhf.solve(atom=uhf.DIMER, xc='pbe', grid=0, basis='sto-3g', scaled=True)
    z, err, dipole = uhf.check(mp)
    assert mp.selection.distant
    assert abs(z.components['ab.dipole'][0, 0]) > 1.e-8
    assert dipole < 1.e-6
    assert err[:, 0].max() < 1.e-7


def test_invalid_xc(monkeypatch):
    mp = uhf.solve(xc='pbe0', fit='J', grid=0)
    with pytest.raises(NotImplementedError, match='mixed DF-J'):
        mp.nuc_grad_method().kernel()
    with monkeypatch.context() as context:
        context.setattr(mp.mf.grids, 'becke_scheme', None)
        with pytest.raises(NotImplementedError, match='Becke'):
            mp.hessian()
    with monkeypatch.context() as context:
        context.setattr(mp.mf.grids, 'quadrature_weights', None)
        with pytest.raises(ValueError, match='quadrature'):
            mp.hessian()
    with monkeypatch.context() as context:
        context.setattr(mp.mf.grids, 'weights', mp.mf.grids.weights*.99)
        with pytest.raises(ValueError, match='parent Fock'):
            mp.field_hessian(mp.s)
    ni = mp.mf._numint
    original = ni.eval_xc_eff

    def corrupt(*args, **kwargs):
        block = original(*args, **kwargs)
        if kwargs.get('deriv') == 3:
            block[3][:] = np.nan
        return block

    monkeypatch.setattr(ni, 'eval_xc_eff', corrupt)
    with pytest.raises(RuntimeError, match='Nonfinite'):
        mp.field_hessian(mp.s)


@pytest.mark.parametrize('xc', ['pbe0', 'tpssh', 'r2scan'])
def test_gpu_reference(xc):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('requires CUDA')
    from benchmarks.dlpno_ump2_audit import reference

    mol = gto.M(atom=uhf.RADICAL, spin=1, basis='6-31g', verbose=0)
    mf = reference(mol, xc, level=0, gpu_scf=True)
    mp = DLPNO_UMP2(mf, auxbasis=uhf.AUX, backend='gpu', T_CUT_PNO=1.e-5, **uhf.TIGHT)
    mp.kernel()
    op = np.einsum('x,xij->ij', uhf.PROBE, mol.intor('int1e_r', comp=3))
    device, host = mp.field_hessian(op), mp.field_hessian(op, backend='numpy')
    for k in device.components:
        assert_allclose(device.components[k], host.components[k], atol=1.e-9, rtol=0.)
    assert_allclose(device.gradient[0], np.einsum('sij,ij->', mp.make_rdm1(), op),
                    atol=1.e-8, rtol=0.)
    mp.mf.grids.weights = mp.mf.grids.weights*.99
    with pytest.raises(ValueError, match='GPU Fock'):
        mp.field_hessian(op)
