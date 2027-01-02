"""Check the device CVS window at every point of the matrix stencil."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto

from benchmarks import adc_cvs_vibration as cv, radc_grad, uadc_grad
from electrolites import _adc_symmetric, radc_grad as grad

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('name,fit,check', [
    ('water', False, False), ('triplet', True, False),
    ('offset', True, False), ('pair', False, True)])
def test_quadratic_device(monkeypatch, name, fit, check):
    calls = []
    responses = []
    solve = _adc_symmetric.solve_block
    centroid = grad._Problem.centroid

    def backend(es, sigma, diag, *args, **kwargs):
        assert kwargs['xp'] is cp and isinstance(diag, cp.ndarray)
        calls.append(len(diag))
        return solve(es, sigma, diag, *args, **kwargs)

    def response(problem):
        result = centroid(problem)
        assert result.backend == 'gpu'
        responses.append(result)
        assert_allclose(result.reference_energy, problem.reference_energy, atol=1.e-13, rtol=0.)
        return result

    args = dict(name=name, fit=fit, both=fit, corr=fit, reference='all-active')
    if name == 'pair':
        mol = gto.M(atom='Li 0 0 0; H 0 0 1.5', basis='sto-3g', verbose=0)
        args.update(name='water', index=1, nstates=2, nroots=4)
    else:
        mol = uadc_grad.radical() if name == 'offset' else radc_grad.water()
    d = np.zeros((mol.natm, 3))
    d[-1] = [.2, -.3, 1.]

    def run(device):
        s = cv.scanner(mol, gpu=device, **args)
        return s.quadratic(d, step=.003, order=2, gradient_check=check)

    cpu = run(False)
    monkeypatch.setattr(_adc_symmetric, 'solve_block', backend)
    monkeypatch.setattr(grad._Problem, 'centroid', response)
    gpu = run(True)
    assert len(calls) >= len(gpu.samples)+1 == 3
    assert len(responses) == (3 if check else 1)
    assert all((p.z_residual is not None) == check for p in gpu.samples)
    for field in ('reference_linear', 'reference_quadratic', 'centroid_gradient'):
        assert_allclose(getattr(cpu, field), getattr(gpu, field), atol=1.e-7, rtol=0.)
    if check:
        for field in ('reference_hessian', 'centroid_hessian'):
            assert_allclose(getattr(cpu, field), getattr(gpu, field), atol=1.e-7, rtol=0.)
        assert_allclose(gpu.branches([1.]).curvatures.mean(), gpu.centroid_hessian[0, 0],
                        atol=1.e-5, rtol=0.)

    # Determine the transformation solely from the central moments. The
    # triplet has zero length dipole and a one-dimensional electronic frame.
    u, _, vt = np.linalg.svd(cpu.moments([0.]) @ gpu.moments([0.]).T)
    q = u @ vt
    for field in ('excitation', 'linear', 'quadratic'):
        assert_allclose(getattr(cpu, field), q @ getattr(gpu, field) @ q.T,
                        atol=1.e-7, rtol=0.)
    assert_allclose(cpu.transition_linear, q @ gpu.transition_linear, atol=1.e-7, rtol=0.)
