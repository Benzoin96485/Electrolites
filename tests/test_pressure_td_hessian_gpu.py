"""Device response including nuclear and independent pressure directions."""
from contextlib import nullcontext

import numpy as np
import pytest
from pyscf.dft import libxc

from benchmarks.pressure_td import solve
from electrolites import pressure_td_hessian as hess
from electrolites.xc_threshold import density_threshold

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name,options', [
    ('water_rhf_pv', {}), ('water_rhf', dict(full=True, triplet=True, surface='SWIG')),
    ('water_cpcm', dict(full=True)), ('water_pv_only', dict(solvent='eq')),
    ('water_pbe', dict(full=True, solvent='opt')),
    ('water_pbe', dict(xc='tpssh', triplet=True, surface='DROP')),
    ('nh2_uhf', dict(solvent='opt', surface='SWIG')),
    ('nh2_uhf', dict(full=True, surface='DROP')),
    ('nh2_pbe0', dict(xc='cam-b3lyp', full=True, solvent='eq')),
    ('nh2_pbe0', dict(xc='tpss', surface='SWIG')),
])
def test_pressure_device(name, options, monkeypatch):
    if 'pbe' in name and not libxc.test_deriv_order(options.get('xc', 'pbe'), 4):
        pytest.skip('requires fourth XC derivatives')

    # Unscreened TPSSh LXC is sensitive to sub-ulp differences in the
    # tail density for T2. Use the same threshold from SCF through LXC.
    if options.get('xc') == 'tpssh' and not hasattr(libxc, 'register_custom_functional_'):
        pytest.skip('requires custom Libxc functional registration')
    context = density_threshold(1.e-11) if options.get('xc') == 'tpssh' else nullcontext()
    with context as prepare:
        _compare(name, dict(options, prepare=prepare), monkeypatch)


def _compare(name, options, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('unexpected CPU reference or response conversion')

    cpu = solve(name, level=0, **options)
    gpu = solve(name, gpu=True, level=0, **options)
    for obj in (gpu._bare._scf, gpu._bare, gpu._original):
        monkeypatch.setattr(obj, 'to_cpu', forbidden, raising=False)
    for nuclear, state in [(True, 1), (False, 2)]:
        a = hess.analyze(cpu, state, nuclear=nuclear)
        b = hess.analyze(gpu, state, nuclear=nuclear)
        assert b['device'] == gpu.e.device.id and b['backend'] == 'gpu'
        assert 'surface_moments' in b['host_terms']
        assert ('pressure_surface_derivatives' in b['host_terms']) == nuclear
        assert b['asymmetry'] < 1.e-8 and b['cpscf_residual'] < 1.e-8
        for key in ('gradient', 'hessian', 'dipole', 'dipole_dipole',
                    'dipole_derivative', 'ground_dipole_derivative', 'ground_dipole_dipole'):
            if key in a:
                np.testing.assert_allclose(b[key], a[key], rtol=2.e-8, atol=3.e-8, err_msg=key)
        for key in a['parameters']:
            if key != 'names':
                np.testing.assert_allclose(b['parameters'][key], a['parameters'][key],
                                           rtol=2.e-8, atol=2.e-8, err_msg=key)
