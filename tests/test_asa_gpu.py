"""CUDA ASA profiles against analytic phases, independent poles and archived controls."""
import json

import numpy as np
import pytest

from benchmarks import asa as benchmark
from benchmarks import asa_gpu, asa_ht, asa_poles, asa_surfaces, asa_thermal
from electrolites import _asa_profiles, _vibronic as vib, asa, vibronic

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

from electrolites import _asa_gpu as gpu


def _compare(options):
    ref = asa.profiles(**options)
    result = asa.profiles(**options, backend='gpu')
    assert ref['backend'] == 'cpu' and result['backend'] == 'gpu'
    for key in ('components', 'absorption', 'activity', 'raman', 'raman_diagonal', 'raman_interference'):
        if key in ref:
            assert isinstance(result[key], np.ndarray)
            # Scale by each line's own peak. Exact cancellations are tested
            # separately from nonzero lines with tiny Boltzmann weights.
            scale = np.max(abs(ref[key]), axis=0)
            error = np.max(abs(result[key]-ref[key]), axis=0)
            assert np.all(error <= 2.e-9*scale+1.e-18), (key, error, scale)
    return result


def test_gaussian_multiwinding():
    # A principal log of the determinant product would reverse the sign
    # near the first time sample. The modes have a nontrivial mixing matrix.
    n = 12
    g, e = np.linspace(135., 190., n), np.linspace(2800., 3450., n)
    j = np.linalg.qr(np.random.default_rng(342).normal(size=(n, n)))[0]
    _, _, d, _, b, c = vib._overlap(g, e, j, np.linspace(-.25, .35, n), False)
    t = np.linspace(.00012, .0018, 59)
    z = np.exp(-1j*np.outer(t, e))
    v, q, minus = vib.gaussian(z, d, b, c)
    zd = z[:, :, None]*d
    bad = np.exp(c+q @ b)/np.sqrt(np.linalg.det(np.eye(n)-zd @ zd))
    assert np.max(abs(1.-bad/v)) > 1.99
    got = gpu._gaussian(cp.asarray(z), cp.asarray(d), cp.asarray(b), c)
    for x, ref in zip(got, (v, q, minus, np.linalg.inv(np.eye(n)+zd))):
        assert isinstance(x, cp.ndarray) and x.dtype == cp.complex128
        np.testing.assert_allclose(x.get(), ref, rtol=3.e-12, atol=1.e-14)


def test_uniform_and_irregular_phase_against_poles():
    # Cross the uniform transform chunk boundary. The subset uses direct
    # quadrature and includes both ends, the origin and the resonance.
    g, e, k = np.array([812.]), np.array([950.]), np.array([-.83])
    x = np.linspace(-4500., 5500., 10001)
    poles, coeff = asa_poles._poles(g, e, k, 0., 1., 38)
    select = [0, 44, 4500, 5448, 8191, 8192, 9999, 10000]
    for detuning in (x, x[select], x[4500:4501]):
        value = _asa_profiles._response(detuning, g, e, k, 70., 0., np.triu_indices(1), xp=cp)
        expected = vib._WN*asa_poles._mean(poles, detuning, 70., 0.) @ coeff
        assert isinstance(value, cp.ndarray)
        np.testing.assert_allclose(value.get(), expected, rtol=2.e-10, atol=1.e-9)


@pytest.mark.parametrize('model,disorder,tensor', [
    (asa_thermal, 'independent', 'isotropic'), (asa_thermal, 'shared', 'norm'),
    (asa_ht, 'independent', 'norm'), (asa_ht, 'shared', 'isotropic'),
    (asa_ht, 'independent', 'symmetric'),
])
def test_thermal_profiles_against_coordinate_integrals(model, disorder, tensor, monkeypatch):
    kw = model.example(disorder, tensor)
    kw['duschinsky'][0, :, 0] *= -.99
    ref = asa_thermal.reference(**kw, levels=20, tail=1.e-18)

    def no_host(*args, **kwargs):
        pytest.fail('CPU time-correlation path called by GPU backend')

    for fn in ('_mixed', '_parallel', '_fourier'):
        monkeypatch.setattr(vibronic, fn, no_host)
    monkeypatch.setattr(vib, 'gaussian', no_host)
    out = asa.profiles(**kw, order=2, branches='all', thermal_tol=1.e-10, backend='gpu')
    np.testing.assert_allclose(out['absorption'], ref['absorption'], rtol=1.e-10)
    for key, expected in asa_thermal.align(ref, out['quanta_change']).items():
        assert np.max(abs(out[key]-expected)/expected.max(axis=0)) < 2.e-9
    assert out['raman_interference'].min() < 0. < out['raman_interference'].max()
    np.testing.assert_allclose(out['raman'], out['raman_diagonal']+out['raman_interference'])


@pytest.mark.parametrize('kind', ['laguerre', 'mixed', 'ht'])
def test_reverse_lines_and_weak_population(kind):
    kw = asa_ht.example('shared', 'isotropic', temperature=80.)
    if kind != 'ht':
        kw.pop('dipole_derivative')
    if kind == 'laguerre':
        kw.pop('duschinsky')
        kw.pop('excited_frequency')
    delta = np.array([700., 1040., 1400., 1740., 2080., 340.])
    x = 20311.
    kw.update(laser=np.sort(np.r_[x, x-delta]), order=2, branches='all',
              thermal_tol=1.e-5, sigma=[7., 7.])
    out = _compare(kw)
    assert len(out['population']) == 1
    rows = np.searchsorted(out['laser'], x-delta)
    ratio = out['activity'][rows, 6+np.arange(6)]/out['activity'][-1, :6]
    np.testing.assert_allclose(ratio, np.exp(-delta/(vibronic._KT*kw['temperature'])), rtol=1.e-8, atol=0.)


def test_soft_parallel_mode():
    kw = dict(frequency=[30.], displacement=[1.55], e00=18600., dipole=.83, gamma=195.,
              temperature=500., grid=np.linspace(16500., 21900., 43), order=2, branches='all')
    out = _compare(kw)
    assert len(out['population']) == 214 and out['omitted_population'] <= 1.e-8
    with pytest.raises(ValueError, match='max_states'):
        asa.profiles(**kw, max_states=10, backend='gpu')


def test_cold_and_hot_sparse_ht_channel_blocks():
    # More signed lines than one GPU HT block. All but the first mode
    # are spectators, so their lines must vanish in both directions.
    f = 700.+143.*np.arange(11)
    d = np.zeros((len(f), 3))
    d[0] = [.137, -.082, 0.]
    kw = dict(frequency=f, displacement=np.r_[-.69, np.zeros(len(f)-1)], dipole_derivative=d,
              e00=18100., dipole=.71, gamma=220., order=2, branches='all',
              thermal_tol=1.e-6, grid=[16600., 18000., 21500.], laser=[17852., 18010.])
    for temp in (0., 55.):
        out = asa.profiles(**kw, temperature=temp, backend='gpu')
        ref = asa.profiles(**dict(kw, frequency=f[:1], displacement=[-.69], dipole_derivative=d[:1]),
                           temperature=temp)
        expected = np.zeros((2, 264))
        expected[:, [0, 11, 132, 143]] = ref['activity']
        np.testing.assert_allclose(out['activity'], expected, rtol=1.e-9, atol=1.e-18)


@pytest.mark.parametrize('mixed', [False, True])
def test_absorption_only_pure_gaussian(mixed):
    kw = dict(frequency=[840.], displacement=[-.69], e00=18100., dipole=0.,
              gamma=0., sigma=138., temperature=275., order=0, max_states=1,
              dipole_derivative=[[.137, -.082, 0.]], dipole_origin='excited',
              grid=np.linspace(16600., 21500., 177))
    if mixed:
        kw.update(excited_frequency=[900.])
    out = _compare(kw)
    assert 'raman' not in out and out['absorption'].max() > 0.


def test_signed_fit_from_zero_with_held_out_lasers():
    kw = dict(frequency=[840.], displacement=[-.69], e00=18100., dipole=.71, gamma=220.,
              grid=np.linspace(16600., 21500., 33), laser=np.linspace(17000., 20200., 19),
              order=2, dipole_derivative=[[.137, -.082, 0.]], dipole_origin='excited')
    data = asa.profiles(**kw)
    guess = dict(kw, displacement=[-.6], dipole_derivative=[[0., -.082, 0.]])
    fit = asa.fit_profiles(**guess, absorption=data['absorption'], raman=1.8*data['raman'],
                           raman_weights=(np.arange(len(kw['laser'])) % 3 != 1)[:, None],
                           vary=dict(displacement=True, dipole_derivative=[[True, False, False]]),
                           backend='gpu')
    assert fit['backend'] == 'gpu' and fit['converged'] and fit['rank'] == 2
    np.testing.assert_allclose(fit['dipole_derivative'], kw['dipole_derivative'], atol=1.e-8)
    np.testing.assert_allclose(fit['displacement'], kw['displacement'], atol=1.e-8)
    np.testing.assert_allclose(fit['raman'], 1.8*data['raman'], rtol=1.e-8)
    assert fit['raman_scale'] == pytest.approx(1.8, abs=1.e-8)


@pytest.mark.parametrize('name', ['split-fine', 'broadcancel'])
def test_archived_negative_total_intensities(name):
    row = json.loads(asa_surfaces.DATA.read_text())['cases'][name]
    kw = asa_surfaces.parameters(row['input'])
    grid = np.linspace(*row['grid'])
    out = asa.profiles(**kw, grid=grid, backend='gpu')
    opts = {k: v for k, v in kw.items() if k not in ('order', 'car')}
    poles = asa_poles.reference(**opts, grid=grid, laser=grid)
    expected = poles['raman']*kw['car']*poles['absorption'].max()/poles['raman'].max()
    assert np.max(abs(out['raman']-expected))/expected.max() < 1.e-9
    assert out['raman'].min() >= 0.
    reported = np.asarray(row['raman']).T
    assert (reported < 0.).sum() == (223 if name == 'split-fine' else 126)
    if name == 'broadcancel':
        common = asa.profiles(**kw, grid=grid, backend='gpu', disorder='shared')
        np.testing.assert_array_equal(common['raman'][:, :2], 0.)


def test_device_inputs_and_nondefault_stream():
    kw = asa_ht.example('shared', 'symmetric', temperature=100.)
    kw.update(order=1, branches='all')
    ref = asa.profiles(**kw)
    with cp.cuda.Stream(non_blocking=True):
        args = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in kw.items()}
        result = asa.profiles(**args, backend='gpu')
    for key in ('grid', 'laser', 'absorption', 'activity', 'raman', 'population'):
        assert isinstance(result[key], np.ndarray)
        np.testing.assert_allclose(result[key], ref[key], rtol=2.e-10, atol=1.e-15)


def test_nonconvergent_quadrature_rejected():
    with pytest.raises(RuntimeError, match='quadrature failed to converge'):
        asa.profiles([900.], [.5], 19000., .8, order=0, grid=[17500., 18500.],
                     gamma=1.e-4, backend='gpu')


def test_uniform_transform_restores_nonzero_block_offset():
    # A later block starts well after t=0. Discarding its absolute origin
    # preserves its norm but ruins interference with preceding blocks.
    rng = np.random.default_rng(121)
    x = np.linspace(-2380., 6110., 1101)
    width = .0017
    t = width*(np.arange(377, 641)[:, None]+(1.+np.polynomial.legendre.leggauss(16)[0])/2.)
    corr = rng.normal(size=(t.size, 3))+1j*rng.normal(size=(t.size, 3))
    result = cp.zeros((len(x), 3), dtype=cp.complex128)
    gpu.fourier(x)(result, cp.asarray(t), cp.asarray(corr), width)
    selected = [0, 31, 77, 592, 995, 1100]
    exact = np.exp(1j*np.outer(x[selected], t.ravel())) @ corr
    np.testing.assert_allclose(result.get()[selected], exact, rtol=1.e-10, atol=2.e-9)


def test_large_mixed_trace_pivots():
    # Exercise the larger batched LU path on the full two-leg absorption
    # matrix, including a thermal leg whose norm approaches one.
    z, d, bias, c = asa_gpu.trace_case()
    expected = vib.gaussian(z, d, bias, c)
    actual = gpu._gaussian(cp.asarray(z), cp.asarray(d), cp.asarray(bias), c)
    # At t=0 the normalized trace is exactly one by completeness. It is
    # more accurate than the eigenvalue sum for this nearly singular case.
    np.testing.assert_allclose(actual[0][0].get(), 1., rtol=0., atol=1.e-12)
    np.testing.assert_allclose(actual[0][1:].get(), expected[0][1:], rtol=1.e-11, atol=1.e-17)
    for x, y in zip(actual[1:3], expected[1:]):
        np.testing.assert_allclose(x.get(), y, rtol=1.e-11, atol=1.e-12)


@pytest.mark.parametrize('name', benchmark.IMDHO)
def test_archived_imdho_joint_fit(name):
    row = json.loads(benchmark.DATA.read_text())['cases'][name]
    result = benchmark.compare(row, backend='gpu')
    assert result['converged'] and result['rank'] == result['nvar']
    assert result['absorption'] < 5.e-5 and result['fit_absorption'] < 3.e-5
    assert result['raman'] < .00018 and result['fit_raman'] < .00013
    assert result['displacement_absolute'] < 1.e-5
