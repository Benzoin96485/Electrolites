"""Full TD second derivatives on device, checked against CPU and a bordered solve."""
import numpy as np
import pytest
from pyscf.dft import libxc

from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_response import ORIGIN, reference
from electrolites import _td_resolvent, multipole, td_response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('case,point', [
    ('hf-s2-vac', False), ('hf-t1-opt', True), ('lda-s1-vac', False),
    ('pbe0-s1-opt', True), ('cam-t1-eq', False), ('tpss-s1-eq', True)])
def test_xy_second_derivatives(case, point, monkeypatch):
    method = case.split('-')[0]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    cpu, state = reference(case, point=point)
    device, _ = reference(case, point=point, gpu=True)
    ref = cpu(tda=False)
    a = td_response.vibrational(ref, state, origin=ORIGIN)
    e = td_response.analyze(ref, state, origin=ORIGIN)
    td = device(tda=False)

    def forbidden(*args, **kwargs):
        pytest.fail('CPU reference conversion inside full TD response')

    for obj in (td, td._scf):
        monkeypatch.setattr(obj, 'to_cpu', forbidden)
    solved = []
    native = _td_resolvent.Spectrum.solve

    def checked(self, rx, ry):
        for value in (self.x, self.y, self.a, self.b, rx, ry):
            assert isinstance(value, cp.ndarray)
        x, y, dw, norm = native(self, rx, ry)
        assert all(isinstance(value, cp.ndarray) for value in (x, y, dw))
        solved.append(len(rx))
        return x, y, dw, norm

    monkeypatch.setattr(_td_resolvent.Spectrum, 'solve', checked)
    b = td_response.vibrational(td, state, origin=ORIGIN)
    fields = cp.asarray(multipole._operators(td.mol, ORIGIN))
    backup = fields.copy()
    f = td_response.operators(td, fields, state)
    cp.testing.assert_array_equal(fields, backup)
    assert solved == [12, 9]
    for result in (b, f):
        assert result['backend'] == 'gpu' and result['reused_cpscf']
        assert result['device'] == td._scf.mo_coeff.device.id
        assert result['root_number'] == state and result['cptd_residual'] < 1.e-8
        assert result['input_root_residual'] < 1.e-7 and result['asymmetry'] < 1.e-8
    assert not set(f['host_terms']) & {'gradient_assembly', 'nuclear_repulsion', 'normal_modes'}
    assert 'normal_modes' in b['host_terms']
    for key in ('gradient', 'hessian', 'dipole', 'dipole_derivative', 'dipole_dipole'):
        np.testing.assert_allclose(b[key], a[key], atol=2.e-7, rtol=0.)
    for key in ('hessian', 'ground_hessian', 'excitation_hessian', 'excitation_gradient'):
        np.testing.assert_allclose(f[key], e[key], atol=2.e-7, rtol=0.)


def test_one_pair_signed_response():
    from benchmarks.td_single_channel import benchmark
    for row in benchmark(2, 1.6, 1.8, gpu=True):
        assert row['stable'] and max(row['errors'].values()) < 1.e-8
