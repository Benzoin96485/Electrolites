"""Device-resident static TDA response with independent CPU references."""
import numpy as np
import pytest
from pyscf.dft import libxc

from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_response import ORIGIN, moments, reference
from electrolites import _tda_cpcm, _tda_gpu, multipole, tda_response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case,point', [
    ('hf-s2-vac', False), ('hf-t1-opt', True), ('lda-s1-vac', False),
    ('pbe0-s1-opt', True), ('cam-t1-eq', False), ('tpss-s1-vac', False)])
def test_native_ao_response(case, point, monkeypatch):
    method = case.split('-')[0]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    cpu, state = reference(case, point=point)
    device, _ = reference(case, point=point, gpu=True)
    a = tda_response.analyze(cpu(), state, origin=ORIGIN)
    td = device()

    def forbidden(*args, **kwargs):
        pytest.fail('CPU conversion or nuclear derivative inside fixed-field calculation')

    for obj in (td, td._scf):
        monkeypatch.setattr(obj, 'to_cpu', forbidden)
    for name in ('first', 'second'):
        monkeypatch.setattr(_tda_gpu, name, forbidden)
    monkeypatch.setattr(_tda_cpcm.Field, 'first', forbidden)
    b = tda_response.analyze(td, state, origin=ORIGIN)
    assert b['reused_cpscf'] and b['backend'] == 'gpu'
    assert b['device'] == td._scf.mo_coeff.device.id
    assert not set(b['host_terms']) & {'gradient_assembly', 'nuclear_repulsion', 'nucleus_surface_integrals'}
    assert abs(a['energy']-b['energy']) < 1.e-8
    assert b['asymmetry'] < 1.e-9 and b['cptda_residual'] < 1.e-9
    for key in ('gradient', 'hessian', 'excitation_hessian', 'ground_hessian'):
        np.testing.assert_allclose(a[key], b[key], atol=5.e-7, rtol=0)
    fields = multipole._operators(td.mol, ORIGIN)
    first = moments(td, state, fields)-multipole._nuclear(td.mol, ORIGIN)
    np.testing.assert_allclose(b['gradient'], first, atol=1.e-8, rtol=0)
    if method == 'hf':
        work = cp.asarray(fields[:3])
        work0 = work.copy()
        result = tda_response.operators(td, work, state)
        cp.testing.assert_array_equal(work0, work)
        np.testing.assert_allclose(result['hessian'], -b['dipole_dipole'], atol=1.e-9, rtol=0)
        with pytest.raises(MemoryError, match='max_memory'):
            tda_response.operators(td, work, state, max_memory=.01)
        with pytest.raises(NotImplementedError, match='real'):
            tda_response.operators(td, work*1j, state)
