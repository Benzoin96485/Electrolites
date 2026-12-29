"""Device eigensystems and coherent spin-transition moments for NMR."""
import numpy as np
import pytest

from electrolites import nmr_spectrum as ns

cp = pytest.importorskip('cupy')
if not cp.cuda.is_available():
    pytest.skip('requires CUDA', allow_module_level=True)


@pytest.mark.parametrize('nucleus', ['H', 'N'])
@pytest.mark.parametrize('mixture', [False, True])
def test_spin_blocks_on_device(monkeypatch, nucleus, mixture):
    symbols = ['H', 'H', 'H', 'N', 'N', 'H']
    rng = np.random.default_rng(23)
    j = rng.normal(size=(6, 6))*20
    kw = dict(symbols=symbols, shieldings=-np.array([1., 2., 1., 5., 8., 1.45]),
              couplings=j+j.T, nucleus=nucleus, coupled=['H', 'N'],
              equivalent=[(0, 2), (3, 4)], frequency=40.,
              abundance={'H': .65, 2: 1., 'N': .14, 4: .72} if mixture else None,
              merge=1e-6, threshold=1e-9)
    ref = ns.simulate(**kw)
    eigh = cp.linalg.eigh
    sizes = []

    def solve(a):
        assert isinstance(a, cp.ndarray)
        sizes.append(len(a))
        return eigh(a)

    def fail(*args, **kwargs):
        pytest.fail('host diagonalization')

    monkeypatch.setattr(np.linalg, 'eigh', fail)
    monkeypatch.setattr(cp.linalg, 'eigh', solve)
    r = ns.simulate(**kw, backend='gpu')
    # The largest proton sector has F=(1, 1/2, 1/2) and M=0. The
    # equivalent N pair contributes one state per F and M in each solve.
    assert max(sizes) == 4
    np.testing.assert_allclose(r.shift, ref.shift, atol=1e-9, rtol=0)
    np.testing.assert_allclose(r.intensity, ref.intensity, atol=2e-11, rtol=0)
    np.testing.assert_allclose(r.weights, ref.weights, atol=2e-11, rtol=0)


def test_nine_inequivalent_protons():
    n = 9
    rng = np.random.default_rng(144)
    j = rng.uniform(-7., 7., (n, n))
    kwargs = dict(symbols='H'*n, shieldings=rng.uniform(20., 22., n),
                  couplings=j+j.T, frequency=40., merge=1e-7, threshold=1e-8)
    ref = ns.simulate(**kwargs)
    r = ns.simulate(**kwargs, backend='gpu')
    assert len(ref.shift) > 1000
    np.testing.assert_allclose(r.shift, ref.shift, atol=1e-9, rtol=0)
    np.testing.assert_allclose(r.intensity, ref.intensity, atol=1e-10, rtol=0)
    np.testing.assert_allclose(r.weights, ref.weights, atol=1e-10, rtol=0)
