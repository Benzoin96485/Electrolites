"""Device singlet equations and host optical response tensors."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_df, adc_polarizability as bench
from electrolites import adc_polarizability as ap

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('name', ['water', 'frozen', 'lih'])
def test_device_sources_and_shifts(name, fit, monkeypatch):
    mf, frozen = bench.molecule(name)
    opts = dict(frozen=frozen, batch_size=2, block_size=1,
                auxbasis=adc_df.RI if fit else None)
    z = np.array([0., .45j, .21, .18+.003j, -.18+.003j])
    a = ap.run(mf, z, **opts)
    seen = []
    original = cp.linalg.solve

    def checked(matrix, rhs):
        assert isinstance(matrix, cp.ndarray) and isinstance(rhs, cp.ndarray)
        if matrix.dtype.kind == 'c':
            assert rhs.shape[-1] == 3 and matrix.shape[1] == a.metadata['singles']
            seen.append(len(matrix))
        return original(matrix, rhs)

    def forbidden(*args, **kw):
        raise AssertionError('attempted a CPU ADC solve')

    monkeypatch.setattr(cp.linalg, 'solve', checked)
    monkeypatch.setattr(ap.adc_ee, '_RADC', forbidden)
    b = ap.run(mf, z, gpu=True, **opts)
    assert seen == [2, 2, 2]
    assert b.backend == 'gpu' and b.residual.max() < 1.e-11
    assert b.metadata['dimension'] == a.metadata['dimension']
    for key in ('positive', 'negative', 'tensor', 'isotropic'):
        assert isinstance(getattr(b, key), np.ndarray)
        assert_allclose(getattr(a, key), getattr(b, key), atol=1.e-8, rtol=1.e-8)


@pytest.mark.parametrize('fit', [False, True])
def test_unequal_monomers(fit):
    row = bench.dispersion('frozen', 'h2', fit, True)
    assert row['err48'] < 1.e-9


def test_archived_tensor():
    row = bench.table(True)
    assert row['residual'] < 1.e-10
