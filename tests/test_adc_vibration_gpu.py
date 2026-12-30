"""A100 tracked state derivatives against independent CPU calculations."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import adc_vibration as controls, radc_grad, uadc_grad

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('uhf,fit', [(False, False), (False, True), (True, False), (True, True)])
def test_same_electronic_model_and_signed_stencil(uhf, fit, monkeypatch):
    from electrolites import _radc_relax
    from electrolites import adc_gpu, adc_vibration, uadc_gpu

    mol = uadc_grad.radical() if uhf else radc_grad.water()
    frozen = ((0, 1), ()) if uhf else (0, 1)
    opts = dict(fit=fit, jk=fit, frozen=frozen)
    cpu = controls.scanner(mol, 0, **opts)
    gpu = controls.scanner(mol, 0, gpu=True, **opts)
    vector = np.array([[.2, .14, -.13], [.3, -.21, .65], [-.1, .09, -.1]])
    a = cpu.directional(vector)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected conventional or CPU ADC route')

    monkeypatch.setattr(adc_vibration, '_eigenpairs', forbidden)
    if fit:
        monkeypatch.setattr(adc_gpu.RADC, '_conventional', forbidden)
        monkeypatch.setattr(uadc_gpu, '_device_transform', forbidden)
        monkeypatch.setattr(_radc_relax._charged_host, '_derivative', forbidden)
    b = gpu.directional(vector)
    p, q = cpu.result, gpu.result
    assert q.response.backend == 'gpu'
    assert q.response.correlation_fitted == q.response.reference_fitted == fit
    assert p.index == q.index
    assert_allclose(p.energies, q.energies, atol=1.e-8, rtol=0.)
    assert_allclose(p.gradient, q.gradient, atol=2.e-8, rtol=0.)
    sign = np.sign(p.transition_dipole @ q.transition_dipole)
    assert_allclose(p.transition_dipole, sign*q.transition_dipole, atol=1.e-8, rtol=0.)
    for key in ('gradient_derivative', 'reference_gradient_derivative',
                'dipole_derivative', 'reference_dipole_derivative', 'transition_derivative'):
        phase = sign if key == 'transition_derivative' else 1.
        assert_allclose(a[key], phase*b[key], atol=2.e-6, rtol=0.)
    assert min(x.overlap for x in b['samples']) > .999


@pytest.mark.parametrize('atom,index,distance,fit', [
    ('Li', 0, 1.7530168384, False), ('B', 2, 1.6223319243, True)])
def test_stationary_cartesian_and_isotopes(atom, index, distance, fit):
    mol = controls.diatomic(atom, distance)
    results = [controls.scanner(mol, index, gpu=gpu, fit=fit, jk=fit).hessian()
               for gpu in (False, True)]
    a, b = results
    for r in results:
        assert max(controls.covariance(r)) < 1.e-4
        assert max(abs(r.point.gradient.ravel())) < 1.e-6
    for key in ('hessian', 'reference_hessian', 'apt', 'reference_apt'):
        assert_allclose(getattr(b, key), getattr(a, key), atol=2.e-6, rtol=0.)
    phase = np.sign(a.point.transition_dipole @ b.point.transition_dipole)
    assert_allclose(b.transition_derivative, phase*a.transition_derivative, atol=2.e-6, rtol=0.)
    for mass in (None, [mol.atom_mass_list(isotope_avg=True)[0], 2.014101778]):
        x, y = [r.ir(mass=mass) for r in results]
        assert_allclose(x['frequency'], y['frequency'], atol=.01, rtol=0.)
        assert_allclose(x['ir_intensity'], y['ir_intensity'], atol=.002, rtol=0.)


def test_uhf_gpu_seed_and_sigma_root_reordering():
    """Changing rank across a pi pair must preserve signed sigma character."""
    from pyscf import scf
    from electrolites.adc_vibration import Scanner

    mol = controls.diatomic('B', 1.4)
    ref = scf.UHF(mol).density_fit(auxbasis='cc-pvdz-jkfit').to_gpu()
    ref.run(conv_tol=1.e-12)
    assert ref.converged and isinstance(ref.mo_coeff, cp.ndarray)
    before = ref.mo_coeff.copy()
    scan = Scanner(ref, index=2, nroots=6, auxbasis='cc-pvdz-ri')
    scan(mol)
    center = scan.result
    assert center.index == 2
    scan(controls.diatomic('B', 1.35))
    assert scan.result.index == 4 and scan.result.overlap > .99
    assert center.transition_dipole @ scan.result.transition_dipole > 0.
    assert scan.result.response.backend == 'gpu'
    assert scan.result.response.reference_fitted and scan.result.response.correlation_fitted
    assert isinstance(scan.base.mo_coeff, np.ndarray)
    assert bool(cp.array_equal(before, ref.mo_coeff))
