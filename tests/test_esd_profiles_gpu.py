"""CUDA thermal absorption, emission and signed profiles against independent controls."""
import numpy as np
import pytest
from pyscf.data import nist
from scipy.special import spherical_jn, voigt_profile
from scipy.stats import poisson

from benchmarks import asa_thermal, esd_gpu, vibronic as benchmark
from electrolites import _vibronic as vib, chiroptical, phosphorescence, vibronic

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

from electrolites import _vibronic_gpu as gpu  # noqa: E402

WN = nist.HARTREE2WAVENUMBER
JOULE = nist.HARTREE2J/WN


def _close(result, expected, tol=2.e-9):
    np.testing.assert_allclose(result, expected, rtol=0., atol=tol*np.max(abs(expected)))


def test_spherical_bessel_zero_switch_and_tail():
    x = np.r_[0., 1.e-18, np.nextafter(2., 1.), 2., np.nextafter(2., 3.),
              np.linspace(0., 100., 10001), np.logspace(-13, 7, 401)]
    for order, value in enumerate(gpu.spherical_jn(cp.asarray(x))):
        assert isinstance(value, cp.ndarray) and value.dtype == cp.float64
        np.testing.assert_allclose(value.get(), spherical_jn(order, x), rtol=0., atol=2.e-15)


def test_complex_mixed_ht_direct_matrix_elements(monkeypatch):
    # Two-mode Gauss-Hermite integration of the actual transition moments.
    # The non-orthogonal transformation includes a mode reflection.
    f, fe = np.array([975., 1500.]), np.array([1190., 1320.])
    j = np.array([[.81, -.55], [-.54, -.83]])
    k = np.array([.43, -.63])
    mu = np.array([.4+.2j, -.8j, .1, .2j, .3+.1j, .1-.3j])
    d = np.array([[.2, -.3j, .05, -.1j, .03, .1], [.1j, .4, .2, .2, -.4j, .04j]])
    temperature = 415.
    grid = np.array([20134., 23620., 24900., 26000., 26658., 27100., 28300., 31678.])
    levels = np.indices((17, 17)).reshape(2, -1).T
    moments = asa_thermal._quadrature(f, fe, k, j, levels, levels, (mu, d, k))
    electric, magnetic = np.split(moments, 2, axis=-1)
    strength = (abs(electric)**2).sum(axis=-1)
    signed = 4*nist.ALPHA*(electric*magnetic.conj()).sum(axis=-1).imag
    eg, ee = levels @ f, levels @ fe
    lines = voigt_profile(grid[:, None]-26000.-np.subtract.outer(ee, eg).T.ravel(), 70., 200.)

    def weights(energy):
        w = np.exp(-energy*JOULE/(nist.BOLTZMANN*temperature))
        return w/w.sum()

    def spectra(intensity):
        absorption = 2./3*grid/WN*(lines @ (intensity*weights(eg)[:, None]).ravel())
        rate = 4./3*nist.ALPHA**3*(grid/WN)**3*nist.HARTREE2J/nist.HBAR
        return absorption, rate*(lines @ (intensity*weights(ee)).ravel())

    def no_cpu(*args, **kwargs):
        pytest.fail('CPU correlation, transform or window integral used by CUDA')

    for fn in ('_mixed', '_parallel', '_fourier', 'spherical_jn'):
        monkeypatch.setattr(vibronic, fn, no_cpu)
    monkeypatch.setattr(vib, 'gaussian', no_cpu)
    opts = dict(frequency=f, displacement=k, e00=26000., grid=grid, gamma=200., sigma=70.,
                temperature=temperature, excited_frequency=fe, duschinsky=j, backend='gpu')
    single = dict(transition_dipole=mu[:3], dipole_derivative=d[:, :3], dipole_origin='excited')
    phase = np.exp(1j*np.array([.87, -1.7, .4]))[:, None]
    with cp.cuda.Stream(non_blocking=True):
        r = vibronic.spectrum(**opts, **single)
        s = chiroptical.spectrum(**opts, **single, magnetic_dipole=mu[3:], magnetic_derivative=d[:, 3:])
        # Phosphorescence uses ground-center slopes and independent sublevel phases.
        p = phosphorescence.spectrum(**opts, transition_dipole=(mu[:3]-k @ d[:, :3])*phase,
                                     dipole_derivative=d[:, :3]*phase[:, None], measure='ground')
    osc, rate = spectra(strength)
    cd, cpl_rate = spectra(signed)
    eps = np.pi*nist.ALPHA**2*nist.BOHR_SI*nist.AVOGADRO/(10*np.log(10.))
    _close(r['oscillator_density'], osc)
    _close(r['rate_density'], rate)
    _close(s['cd'], cd*eps)
    _close(s['cpl'], cpl_rate*grid*JOULE)
    _close(s['differential_rate_density'], cpl_rate)
    for value in p['sublevel_rate_density']:
        _close(value, abs(np.linalg.det(j))*rate)
    _close(p['radiative_rate'], abs(np.linalg.det(j))*r['radiative_rate'], 1.e-11)


def test_emission_phase_and_thermal_normalization():
    # Reverse the stiff and soft surfaces. Near the first times the
    # principal square root of the combined determinant has the wrong sign.
    n = 12
    g, e = np.linspace(2800., 3450., n), np.linspace(135., 190., n)
    j = np.linalg.qr(np.random.default_rng(342).normal(size=(n, n)))[0]
    k = np.linspace(-.25, .35, n)
    overlap = vib._overlap(g, e, j, k, False)
    t = np.r_[0., np.linspace(.00012, .0018, 59)]
    kt = vibronic._KT*110.
    args = (g, e, k, np.ones(1), overlap, None, kt)
    trace = gpu.trace(*args)(cp.asarray(t))
    assert isinstance(trace, cp.ndarray) and trace.dtype == cp.complex128
    expected = vibronic._mixed(t, g, e, overlap, np.ones(1), None, kt)
    _close(trace.get(), expected, 3.e-12)
    _close(trace[0].get(), np.ones(2), 3.e-12)
    a2, cross, d2, a, b, log_c2 = overlap
    matrix, bias = np.block([[a2, cross], [cross.T, d2]]), np.r_[a, b]
    z = np.exp(1j*np.outer(t, np.r_[g, -e]))
    q = np.exp(-e/kt)
    z[:, n:] *= q
    zd = z[:, :, None]*matrix
    mean = np.linalg.solve(np.eye(2*n)-zd, (z*bias)[:, :, None])[:, :, 0]
    principal = np.exp(log_c2+np.log1p(-q).sum()+mean @ bias)/np.sqrt(np.linalg.det(np.eye(2*n)-zd @ zd))
    assert np.max(abs(1.-principal/expected[:, 1])) > 1.99


def test_narrow_lines_across_time_blocks():
    grid = np.linspace(17000., 23000., 257)
    k = .92
    r = vibronic.spectrum([918.], [k], 19000., [0., 1j, 0.], temperature=0., gamma=2.5,
                          grid=grid, backend='gpu')
    assert r['quadrature_points'] > 16*8192
    n = np.arange(20)
    for sign, key in ((1, 'oscillator_density'), (-1, 'rate_density')):
        line = voigt_profile(grid[:, None]-19000.-sign*918.*n, 0., 2.5) @ poisson.pmf(n, .5*k*k)
        factor = (2./3*grid/WN if sign == 1 else
                  4./3*nist.ALPHA**3*(grid/WN)**3*nist.HARTREE2J/nist.HBAR)
        _close(r[key], line*factor, 2.e-10)


def test_cpu_electronic_gpu_spectrum():
    row = benchmark.cases()['h2']
    results = benchmark.run(row, electronic=True, spectral_backend='gpu')
    assert results['fluorescence']['backend'] == 'cpu'
    assert all(r['spectral_backend'] == 'gpu' for r in results.values())
    metrics = benchmark.compare(row, results)
    assert max(metrics[k] for k in ('absorption', 'fluorescence', 'rate')) < .007


def test_cartesian_wrappers_and_host_metadata():
    row = benchmark.cases()['mixj']['model']
    mol, h, mass = benchmark.inputs(row)
    excited, he, _ = benchmark.inputs(row['es'])
    gap = row['adiabatic_cm']/WN
    pair = (mol, h, excited, he, gap)
    mu = np.array([.3j, -.21, .02])
    args = dict(grid=[66500., 71442., 74600., 80700.], sigma=150., gamma=300., mass=mass)
    for fn, values in (
            (vibronic.vertical_gradient, (mol, h, gap, np.zeros((mol.natm, 3)), mu)),
            (vibronic.adiabatic_hessians, (*pair, mu)),
            (phosphorescence.adiabatic_hessians, (*pair, np.diag(mu)))):
        host = fn(*values, **args)
        device = fn(*values, **args, backend='gpu')
        assert host['spectral_backend'] == 'cpu' and device['spectral_backend'] == 'gpu'
        assert 'backend' not in device
        assert isinstance(device['modes'], np.ndarray)
        _close(device['rate_density'], host['rate_density'], 1.e-10)
        _close(device['radiative_rate'], host['radiative_rate'], 1.e-11)


def test_weak_high_frequency_tail():
    # This low-energy origin amplifies even tiny numerical errors by nu^4.
    direct = esd_gpu.sih2_sum()
    assert direct['final_states'] == 14 and direct['omitted_probability_bound'] < 2.e-24
    assert direct['rates'][0] < 2.e-24
    assert direct['rates'][2] == pytest.approx(.02642868, rel=1.e-6)
    for backend in ('cpu', 'gpu'):
        assert direct[backend]['power_error'] < 2.e-10
        assert direct[backend]['rate_error'] < 5.e-12
