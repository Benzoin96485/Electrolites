"""EEQ radius response and electric tensors on GPU4PySCF without fitted data."""
import numpy as np
import pytest

from benchmarks.draco_hessian import _case
from electrolites import moist_electric
from test_draco_electric import molecule

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('spin,opts', [
    (0, {}), (1, dict(model='cosmo', gaussian=True)),
    (0, dict(xc='pbe0', fit=True, gaussian=True)),
    (1, dict(xc='pbe', fit=True)), (0, dict(xc='tpss', fit=True)),
])
def test_tensors(spin, opts):
    mol = molecule(spin)
    cpu = _case(mol, order=11, **opts)
    gpu = _case(mol, order=11, gpu=True, **opts)
    reference = moist_electric.raman_response(cpu)
    result = moist_electric.raman_response(gpu)
    assert result['backend'] == 'gpu' and isinstance(gpu.mo_coeff, cp.ndarray)
    assert result['stencil_evaluations'] == 0 and result['translation'] < 1.e-6
    assert result['field_residual'] < 1.e-8 and result['second_residual'] < 1.e-8
    for key in ('polarizability', 'hyperpolarizability', 'derivative', 'radius_response',
                'radius_derivative', 'radius_jacobian', 'fixed_radii'):
        assert isinstance(result[key], np.ndarray)
        np.testing.assert_allclose(result[key], reference[key], atol=2.e-5, rtol=0.)
    beta = moist_electric.hyperpolarizability(gpu)
    np.testing.assert_allclose(result['hyperpolarizability'], beta, atol=3.e-7, rtol=0.)
