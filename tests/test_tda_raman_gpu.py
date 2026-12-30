"""Device field derivatives against independent CPU calculations."""
import numpy as np
import pytest
from pyscf.dft import libxc

from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_response import ORIGIN, reference
from electrolites import td_response, tda_response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('response', [tda_response, td_response], ids=['tda', 'full'])
@pytest.mark.parametrize('case,point', [
    ('hf-s2-vac', False), ('hf-s1-opt', False), ('hf-t1-eq', True),
    ('lda-s1-vac', False), ('pbe0-s1-vac', False), ('cam-t1-eq', True), ('tpss-s1-opt', False)])
def test_device(case, point, response, monkeypatch):
    method = case.split('-')[0]
    if method != 'hf' and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    build, state = reference(case, point=point)
    device, _ = reference(case, point=point, gpu=True)
    tda = response is tda_response
    a = response.raman(build(tda=tda), state, origin=ORIGIN, laser_nm=785.)
    td = device(tda=tda)
    coeff = td._scf.mo_coeff.copy()
    if not case.endswith('vac'):
        q = td._scf.with_solvent._intermediates['q'].copy()

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    for obj in (td, td._scf):
        monkeypatch.setattr(obj, 'to_cpu', forbidden)
    b = response.raman(td, state, origin=ORIGIN, laser_nm=785.)
    assert b['device'] == td._scf.mo_coeff.device.id and b['backend'] == 'gpu'
    assert 'normal_modes' in b['host_terms']
    assert b['cptda_residual' if tda else 'cptd_residual'] < 1.e-8
    assert b['field_solves'] == (0 if method == 'hf' else 12)
    if method == 'hf':
        assert b['adjoint_residual'] < 1.e-8 and b['beta_asymmetry'] < 1.e-8
        np.testing.assert_allclose(response.hyperpolarizability(td, state),
                                   b['hyperpolarizability'], atol=1.e-8)
    else:
        assert b['minimum_overlap'] > .9999 and b['scf_residual'] < 2.1e-12
    tol = 1.e-7 if method == 'hf' else 1.e-5
    for key in ('gradient', 'hessian', 'dipole', 'dipole_derivative', 'dipole_dipole',
                'hyperpolarizability', 'derivative'):
        np.testing.assert_allclose(b[key], a[key], atol=tol, rtol=1.e-8, err_msg=key)
    # Normal mode phases can differ between devices.
    for key in ('frequency', 'activity', 'depolarization', 'stokes'):
        np.testing.assert_allclose(b[key], a[key], atol=2.e-4, rtol=2.e-5, err_msg=key)
    cp.testing.assert_array_equal(coeff, td._scf.mo_coeff)
    if not case.endswith('vac'):
        cp.testing.assert_array_equal(q, td._scf.with_solvent._intermediates['q'])
