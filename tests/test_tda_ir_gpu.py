"""Combined nuclear and electric response on the device."""
import numpy as np
import pytest
from pyscf.dft import libxc

from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_ir import benchmark
from benchmarks.tda_response import ORIGIN, reference
from electrolites import tda_response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case,point', [
    ('hf-s2-vac', False), ('hf-t1-eq', True), ('lda-s1-vac', False),
    ('pbe0-t1-opt', True), ('cam-s1-opt', False), ('tpss-s1-opt', False)])
def test_mixed_device(case, point, monkeypatch):
    method = case.split('-')[0]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    build, state = reference(case, point=point)
    device, _ = reference(case, point=point, gpu=True)
    a = tda_response.vibrational(build(), state, origin=ORIGIN)
    td = device()

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected CPU conversion')

    for obj in (td, td._scf):
        monkeypatch.setattr(obj, 'to_cpu', forbidden)
    b = tda_response.vibrational(td, state, origin=ORIGIN)
    assert b['device'] == td._scf.mo_coeff.device.id
    assert b['backend'] == 'gpu' and b['reused_cpscf']
    assert 'normal_modes' in b['host_terms']
    assert b['asymmetry'] < 1.e-9 and b['cptda_residual'] < 1.e-9
    np.testing.assert_array_equal(b['mode_index'], a['mode_index'])
    for key in ('gradient', 'hessian', 'dipole', 'dipole_derivative', 'dipole_dipole'):
        np.testing.assert_allclose(b[key], a[key], atol=1.e-7, rtol=1.e-8)
    for key in ('all_frequencies', 'ir_intensity'):
        np.testing.assert_allclose(b[key], a[key], atol=1.e-4, rtol=1.e-6)


def test_device_moment_and_field_gradient():
    r = benchmark('hf-s1-vac', gpu=True)
    assert r['overlap'] > .999
    assert max(r['moment'][-1], r['force'][-1]) < 1.e-6
