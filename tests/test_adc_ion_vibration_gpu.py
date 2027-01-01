"""A100 parity, explicit spin selection and real geometry tests for ion bands."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import adc_ion_vibration as checks
from electrolites import adc_ion_vibration as iv

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('uhf,kind,fit,jk', [
    (False, 'ip', True, True), (False, 'ea', False, True), (False, 'cvs-ip', False, False),
    (True, 'ip', False, False), (True, 'ea', False, False), (True, 'cvs-ip', True, False)])
def test_dyson_and_derivatives(uhf, kind, fit, jk, monkeypatch):
    from electrolites import adc_gpu, uadc_gpu, _radc_relax, _adc_ion_solve

    mol = checks.uadc_grad.radical() if uhf else checks.radc_grad.water()
    core = (((0,), (0,)) if uhf else (0,)) if kind == 'cvs-ip' else None
    frozen = None if core else (((0, 1), ()) if uhf else (0, 1))
    options = dict(core=core, frozen=frozen, fit=fit, jk=jk)
    cpu = checks.scanner(mol, kind, **options)
    gpu = checks.scanner(mol, kind, gpu=True, **options)
    u = np.array([[.2, .14, -.13], [.3, -.21, .65], [-.1, .09, -.1]])
    a = cpu.directional(u)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected conventional transform or CPU ADC solve')

    monkeypatch.setattr(_adc_ion_solve, '_block', forbidden)
    if fit:
        monkeypatch.setattr(adc_gpu.RADC, '_conventional', forbidden)
        monkeypatch.setattr(uadc_gpu, '_device_transform', forbidden)
        monkeypatch.setattr(_radc_relax._charged_host, '_derivative', forbidden)
    b = gpu.directional(u)
    p, q = cpu.result, gpu.result
    assert q.response.backend == 'gpu'
    assert q.response.correlation_fitted == fit and q.response.reference_fitted == jk
    assert p.channel == q.channel and p.index == q.index
    assert_allclose(p.energies, q.energies, atol=1.e-8, rtol=0.)
    assert_allclose(p.gradient, q.gradient, atol=2.e-8, rtol=0.)
    sign = np.sign(np.sum(p.dyson*q.dyson))
    assert_allclose(p.dyson, sign*q.dyson, atol=1.e-8, rtol=0.)
    for key in ('gradient_derivative', 'reference_gradient_derivative', 'pole_derivative',
                'dipole_derivative', 'reference_dipole_derivative', 'dyson_gram'):
        assert_allclose(a[key], b[key], atol=3.e-6, rtol=0.)
    assert min(x.overlap for x in b['samples']) > .999


@pytest.mark.parametrize('uhf,core', [(False, (1,)), (True, ((0, 1), (0,)))])
def test_selected_gpu_core_against_determinants(uhf, core):
    mol = checks.uadc_grad.radical() if uhf else checks.radc_grad.water()
    e, pole, dyson = checks._reference(mol, 'ip', 0, fit=True, core=core)
    s = checks.scanner(mol, 'cvs-ip', gpu=True, core=core, fit=True)
    s(mol)
    p = s.result
    assert_allclose([p.energy, p.response.reference_energy], e, atol=1.e-8, rtol=0.)
    assert_allclose(p.weight, pole, atol=1.e-8, rtol=0.)
    assert_allclose(p.dyson*np.sign(np.sum(dyson*p.dyson)), dyson, atol=2.e-8, rtol=0.)


def test_signed_addition_cartesian_hessians_and_band():
    initial, final = [checks.molecule('BeH+', r) for r in (1.34200347653, 1.31819805372)]
    pairs = []
    for gpu in (False, True):
        s = checks.scanner(initial, 'ea', gpu=gpu)
        a = s.hessian()
        s(final)
        b = s.hessian()
        pairs.append((a, b))
    for cpu, gpu in zip(*pairs):
        assert checks.covariance(gpu) < 1.e-5
        for key in ('hessian', 'reference_hessian', 'apt', 'reference_apt',
                    'pole_derivative', 'dyson_gram'):
            assert_allclose(getattr(gpu, key), getattr(cpu, key), atol=2.e-6, rtol=0.)
    results = []
    for (a, b), backend in zip(pairs, ('cpu', 'gpu')):
        ir = b.ir(mass=[9.012, 2.014])
        band = a.band(b, operator='dyson')
        assert band.e00_ev < 0.
        spectrum = band.spectrum(np.linspace(6.8, 8., 451), temperature=300.,
                                 axis='affinity', backend=backend)
        results.append((ir, spectrum))
    for i, keys in enumerate((('frequency', 'ir_intensity'), ('density', 'integrated_weight'))):
        for key in keys:
            assert_allclose(results[0][i][key], results[1][i][key], atol=3.e-5, rtol=0.)


def test_signed_crossing():
    m = checks.molecule('BH+', .90)
    s = checks.scanner(m, 'ea', gpu=True)
    s(m)
    a = s.result
    s(checks.molecule('BH+', .89))
    b = s.result
    assert a.channel == b.channel == 'beta' and b.overlap > .999
    assert (a.index, b.index) == (0, 2)
    assert a.response.omega < 0. and b.response.omega < 0.


@pytest.mark.parametrize('linear,mixed', [(True, False), (False, True), (True, True)])
def test_cuda_thermal_trace(linear, mixed, monkeypatch):
    from electrolites import vibronic

    op = np.array([[.5, -.5], [.17, .2], [.09, -.23]])
    b = iv.Band('cvs-ip', [712., 945.], [.31, -.88], 538.5, .5,
                dyson_gram=op @ op.T if linear else None,
                final_frequency=[815., 776.] if mixed else None,
                duschinsky=[[.96, -.28], [.28, .96]] if mixed else None)
    grid = np.linspace(537.5, 539.5, 417)
    opts = dict(temperature=370., gamma_ev=.03, sigma_ev=.016)
    cpu = b.spectrum(grid, **opts)

    def forbidden(*args, **kwargs):
        raise AssertionError('host oscillator or Fourier fallback')

    for name in ('_parallel', '_mixed', '_fourier'):
        monkeypatch.setattr(vibronic, name, forbidden)
    device = b.spectrum(cp.asarray(grid), backend='gpu', **opts)
    assert device['spectral_backend'] == 'gpu'
    assert isinstance(device['density'], np.ndarray)
    for key in ('density', 'fc_density', 'integrated_weight'):
        assert_allclose(device[key], cpu[key], atol=2.e-9, rtol=0.)


def test_cvs_multiplet_window():
    from pyscf import scf

    m = checks.molecule('LiH', 1.55)
    with pytest.raises(ValueError, match='degenerate CVS group'):
        iv.Scanner(scf.RHF(m), 'cvs-ip', core_orbitals=(0,), nroots=4, min_weight=.15)(m)
    gpu = checks.scanner(m, 'cvs-ip', core=(0,), gpu=True, min_weight=.15)
    gpu(m)
    assert gpu.result.energies.shape == (3,)
    assert_allclose(gpu.result.response.omega, 2.3361208, atol=5.e-8, rtol=0.)
