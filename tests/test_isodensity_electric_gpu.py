"""Field, contour and second-order density response with GPU4PySCF."""
import numpy as np
import pytest

from benchmarks.isodensity_hessian import _case
from electrolites import isodensity_electric as electric
from test_isodensity_electric import molecule

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('spin,options', [
    (0, dict(model='cpcm', point=True)),
    (1, dict(model='pv')),
    (0, dict(model='mix', xc='pbe0', fit=True)),
    (1, dict(model='slic', xc='pbe', fit=True)),
])
def test_contour_response(spin, options):
    mol = molecule(spin)
    reference, gpu = (_case(mol, gpu=flag, **options) for flag in (False, True))
    result, device = (electric.raman_response(obj, step=.0005) for obj in (reference, gpu))
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    assert device['backend'] == 'gpu' and device['stencil_evaluations'] == 24
    assert device['field_residual'] < 1.e-8 and device['second_residual'] < 1.e-8
    assert device['beta_difference'] < 2.e-6 and device['translation'] < 2.e-6
    for key in ('dipole', 'polarizability', 'hyperpolarizability', 'density_beta',
                'derivative', 'medium_response', 'density_response'):
        assert isinstance(device[key], np.ndarray)
        np.testing.assert_allclose(device[key], result[key], atol=3.e-5, rtol=0.)
    for key in ('coords', 'normals', 'area', 'total_area', 'volume'):
        np.testing.assert_allclose(device['surface_response'][key],
                                   result['surface_response'][key], atol=3.e-5, rtol=0.)
