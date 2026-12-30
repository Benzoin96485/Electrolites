"""Device inputs, stream isolation and CUDA line-profile stress tests."""
import numpy as np
import pytest
from pyscf.data import nist
from scipy.special import voigt_profile

from electrolites import _golden_rule, _ic_vibronic, nonradiative as nr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

FACTOR = 4*np.pi**2*nist.LIGHT_SPEED_SI*100
WN = nist.HARTREE2WAVENUMBER


def test_multi_block_degenerate_rotation_nondefault_stream(monkeypatch):
    rng = np.random.default_rng(543)
    n = 18  # signed matrices exceed one warp
    f = np.full(n, 830.)
    opts = dict(frequency=f, displacement=.21*rng.normal(size=n), e00=3600.,
                temperature=510., gamma=38., sigma=0., nac=.003*rng.normal(size=n))
    reference = nr.ic(**opts)

    def fail(*args, **kwargs):
        pytest.fail('unexpected host time correlation or dense spectral calculation')

    for module, name in ((_golden_rule, '_mixed'), (_golden_rule, '_parallel'),
                         (_ic_vibronic, 'voigt_profile'), (np.linalg, 'eigh')):
        monkeypatch.setattr(module, name, fail)
    with cp.cuda.Stream(non_blocking=True):
        gpu = nr.ic(**opts, backend='gpu', duschinsky=np.linalg.qr(rng.normal(size=(n, n)))[0])
        assert gpu['quadrature_points'] > 4194304//(2*n)**2
        np.testing.assert_allclose(gpu['rate'], reference['rate'], rtol=1.e-10)
        parallel = nr.ic(**opts, backend='gpu')
        np.testing.assert_allclose(parallel['rate'], reference['rate'], rtol=1.e-10)
        y = nr.ic_vibronic(cp.asarray([833.]), cp.asarray([[[.003j]]]), levels=4,
                           initial_hamiltonian=[[890.]], final_hamiltonian=[[0.]],
                           initial_slopes=[[[0.]]], final_slopes=[[[0.]]],
                           temperature=0., gamma=87., sigma=95., backend='gpu')
        exact = FACTOR*.003**2*833.*WN/2*voigt_profile(57., 95., 87.)
        np.testing.assert_allclose(y['rate'], exact, rtol=1.e-12)
        assert isinstance(y['initial_levels'], np.ndarray) and y['spectral_backend'] == 'gpu'


@pytest.mark.parametrize('sigma,gamma', [(0., .5), (1., 0.), (1., 1.e-22), (1., 1.e-5),
                                         (1., .3), (1., 1.4142), (1., np.sqrt(2.)), (1., 1.e10)])
def test_voigt_wings_and_limits(sigma, gamma):
    from electrolites._golden_rule_gpu import voigt_profile as device

    x = np.r_[np.linspace(-66., 66., 20001), np.logspace(-22, 22, 521)]
    y = device(cp.asarray(x), sigma, gamma)
    np.testing.assert_allclose(y.get(), voigt_profile(x, sigma, gamma), rtol=3.e-13, atol=1.e-290)


def test_supplied_device_groups():
    nac = cp.asarray([[[.001j], [.003]]])
    out = nr.ic_subspace(cp.asarray([870.]), cp.asarray([.3]), cp.asarray(130.),
                         nac=nac, initial_offsets=cp.diag(cp.asarray([-30., 30.])), backend='gpu')
    assert out['spectral_backend'] == 'gpu' and isinstance(out['pair_rates'], np.ndarray)
    np.testing.assert_array_equal(out['pair_gaps'], [[100., 160.]])
    assert np.all(out['pair_rates'] > 0.)


def test_refinement_bound_and_temperature():
    with pytest.raises(RuntimeError, match='quadrature'):
        nr.ic([810.], [.3], 6000., [.002], gamma=.0001, backend='gpu')
    with pytest.raises(ValueError, match='temperature'):
        nr.ic([810.], [.3], 6000., [.002], temperature=1.e30, backend='gpu')
    with pytest.raises(ValueError, match='singular'):
        nr.ic([810.], [.3], 6000., [.002], duschinsky=[[0.]], backend='gpu')
    with pytest.raises(ValueError, match='max_dimension'):
        nr.ic_vibronic([825.], [[[.003j]]], levels=50, max_dimension=49,
                       initial_hamiltonian=[[0.]], final_hamiltonian=[[0.]],
                       initial_slopes=[[[0.]]], final_slopes=[[[0.]]], backend='gpu')


def test_large_degenerate_block_across_channel_tiles():
    # 3240 pairs at 18 modes require more than one 64 MiB covariance
    # coefficient table. The cold isotropic vacuum is rotation invariant.
    rng = np.random.default_rng(190)
    shape = (54, 60, 18)
    d = .003*(rng.normal(size=shape)+1j*rng.normal(size=shape))
    q = np.linalg.qr(rng.normal(size=(18, 18)))[0]
    r = nr.ic_subspace(np.full(18, 830.), np.zeros(18), 900., d, duschinsky=q,
                       temperature=0., gamma=55., sigma=240., backend='gpu')
    line = FACTOR*WN*830./2*voigt_profile(70., 240., 55.)
    expected = line*(abs(d)**2).sum(axis=-1)
    np.testing.assert_allclose(r['pair_rates'], expected, rtol=2.e-11)
    np.testing.assert_allclose(r['rate'], expected.sum(axis=0).mean(), rtol=2.e-11)
