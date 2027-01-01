"""Device CVS-EE root windows, centroid Hessians and transported moments."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_cvs_vibration as checks, adc_vibration as avchecks
from benchmarks import radc_grad, uadc_grad
from electrolites import _adc_symmetric, adc_cvs_vibration as cv, adc_vibration as av

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(autouse=True)
def _window(monkeypatch):
    calls = []
    original = _adc_symmetric.solve_block

    def backend(es, sigma, diag, *args, **kwargs):
        if kwargs['xp'] is cp:
            assert isinstance(diag, cp.ndarray)
            calls.append(len(diag))
        return original(es, sigma, diag, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError('an unprojected valence solver was called')

    monkeypatch.setattr(av, '_solve', forbidden)
    monkeypatch.setattr(_adc_symmetric, 'solve_block', backend)
    yield
    assert calls


@pytest.mark.parametrize('name,corr,both', [
    ('water', False, False), ('triplet', True, False),
    ('unequal', True, True), ('offset', False, True)])
def test_gpu_core_point(name, corr, both):
    mol = (uadc_grad.radical() if name in ('unequal', 'offset') else radc_grad.water())
    points = []
    for gpu in (False, True):
        s = checks.scanner(mol, name, fit=True, gpu=gpu, jk=False, corr=corr, both=both)
        s(mol)
        points.append(s.result)
    a, b = points
    assert isinstance(b, cv.Point) and b.response.backend == 'gpu'
    assert b.core_orbitals == a.core_orbitals and b.frozen == a.frozen
    assert b.indices == a.indices and b.groups == a.groups
    for field in ('energy', 'gradient', 'dipole', 'dm1', 'reference_gradient'):
        assert_allclose(getattr(a.response, field), getattr(b.response, field), atol=1.e-8, rtol=0.)
    assert_allclose(a.strength_tensor, b.strength_tensor, atol=1.e-9, rtol=0.)
    if name == 'triplet':
        assert b.oscillator_strength < 1.e-15


def test_gpu_rank_crossing():
    rows = list(checks.crossing(gpu=True))
    assert [row['group'] for row in rows] == [(2, 3), (3, 4), (4,), (2,)]


def test_gpu_pi_pair_cartesian_response():
    mol = avchecks.diatomic('Li', 1.50008015088)
    results = []
    for gpu in (False, True):
        s = checks.scanner(mol, 'water', index=1, nstates=2, nroots=4, gpu=gpu)
        results.append(s.hessian())
    cpu, device = results
    assert checks._covariance(device) < 2.e-6
    assert all(p.indices == (1, 2) and p.overlap > .999 for p in device.samples)
    for field in ('hessian', 'apt', 'reference_hessian', 'reference_apt', 'strength_derivative'):
        assert_allclose(getattr(cpu, field), getattr(device, field), atol=2.e-6, rtol=0.)
    # A single orthogonal frame at the center applies to the whole
    # derivative. Fit only on the central dipoles, never on a stencil.
    u, _, vh = np.linalg.svd(cpu.point.transition_dipole @ device.point.transition_dipole.T)
    aligned = np.einsum('ij,axjy->axiy', u @ vh, device.transition_derivative)
    assert_allclose(cpu.transition_derivative, aligned, atol=2.e-6, rtol=0.)
    assert_allclose(checks._isotopes(device), checks._isotopes(cpu), atol=1.e-4, rtol=0.)


def test_gpu_open_shell_fitted_pair():
    mol = avchecks.diatomic('B', 1.25856965287)
    motion = np.zeros((2, 3))
    motion[1] = [.2, -.3, 1.]
    results = []
    for gpu in (False, True):
        s = checks.scanner(mol, 'radical', nstates=2, nroots=4, fit=True, jk=True, gpu=gpu)
        results.append(s.directional(motion))
    cpu, device = results
    for key in ('gradient_derivative', 'reference_gradient_derivative', 'strength_derivative',
                'dipole_derivative', 'reference_dipole_derivative'):
        assert_allclose(cpu[key], device[key], atol=3.e-6, rtol=0.)
