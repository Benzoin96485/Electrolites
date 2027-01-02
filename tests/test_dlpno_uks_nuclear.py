"""Second nuclear and field derivatives with spin-dependent moving grids."""
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import dlpno_uks_nuclear as check, dlpno_ump2_nuclear as b
from electrolites import dlpno_field
from electrolites.dhdft import PARAMETERS


@pytest.mark.parametrize('xc,fit', check.CASES)
def test_displaced(xc, fit):
    err, z = b.direction(xc=xc, fit=fit, scaled=True, grid=0)
    assert max(err[k] for k in ('gradient', 'dipole', 'mixed')) < 5.e-8
    assert max(err.values()) < 2.e-6
    if 'hessian' in err:
        assert err['hessian'] < 5.e-8
    assert z.diagnostics[0]['xc']['moving']
    assert abs(z.total[0, 1]) > .01


@pytest.mark.parametrize('fit', [None, 'JK'])
def test_short_range(fit):
    # Larger steps cross the discontinuity in the wPBEh reduced gradient.
    err, _ = b.direction(xc='hse06', fit=fit, scaled=True, grid=0, step=.0001)
    assert err['hessian'] < 1.e-7
    assert err['mixed'] < 1.e-8
    assert err['energy'] < 5.e-5


def test_double_hybrid_ir():
    xc, os, ss = PARAMETERS['B2PLYP']
    mp = b.field.solve(xc=xc, grid=0, full=True, basis='sto-3g')
    mp.c_os, mp.c_ss = os, ss
    mp.kernel()
    r = mp.infrared()
    assert_allclose(r['apt'].sum(axis=0), 0., atol=1.e-8)
    assert_allclose(r['hessian'].sum(axis=0), 0., atol=1.e-8)
    assert_allclose(r['gradient'], mp.nuc_grad_method().kernel(), atol=1.e-8, rtol=0.)
    assert_allclose(r['polarizability'], mp.analytic_polarizability(), atol=1.e-8, rtol=0.)
    assert_allclose(r['dipole'], mp.dipole(), atol=1.e-8, rtol=0.)
    assert (r['ir_intensity'] > 0.).all()


@pytest.mark.parametrize('xc', ['pbe0', 'tpssh', 'r2scan'])
def test_gpu_reference(xc):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('requires CUDA')
    from benchmarks.dlpno_ump2_audit import reference

    f = b.field
    mol = gto.M(atom=f.RADICAL, spin=1, basis='6-31g', verbose=0)
    mf = reference(mol, xc, level=0, gpu_scf=True)
    mp = f.DLPNO_UMP2(mf, auxbasis=f.AUX, backend='gpu', T_CUT_PNO=1.e-5, **f.TIGHT)
    mp.kernel()
    d, v = b.DISPLACEMENT, f.PROBE
    device, host = (dlpno_field.nuclear_hessian(mp, [d, 0*d], fields=[0*v, v], backend=backend)
                    for backend in (None, 'numpy'))
    for k in device.components:
        assert_allclose(device.components[k], host.components[k], atol=1.e-9, rtol=0.)
    assert_allclose(device.gradient[0], (mp.nuc_grad_method().kernel()*d).sum(), atol=1.e-8)
    assert_allclose(device.gradient[1], -mp.dipole() @ v, atol=1.e-8)
