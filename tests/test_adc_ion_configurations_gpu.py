"""CUDA charged configurations against ordered Slater determinants."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_ion_configurations as checks, radc_triplet
from electrolites import _adc_symmetric, adc_charged as ions, adc_ion_configurations as cfg

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(autouse=True)
def _device(monkeypatch):
    original = _adc_symmetric.solve_block
    seen = []

    def solve(es, sigma, diag, *args, **kwargs):
        assert kwargs['xp'] is cp and isinstance(diag, cp.ndarray)
        result = original(es, sigma, diag, *args, **kwargs)
        assert isinstance(result[1], cp.ndarray)
        seen.append(es.method_type)
        return result

    monkeypatch.setattr(_adc_symmetric, 'solve_block', solve)
    yield
    assert seen and set(seen) <= {'ip', 'ea'}


@pytest.mark.parametrize('uhf,sector,fit', product((False, True), ('ip', 'ea'), (False, True)))
def test_signed_device_terms(uhf, sector, fit):
    checks.tiny(uhf, sector, fit, gpu=True)


@pytest.mark.parametrize('uhf,corr,both', product((False, True), repeat=3))
def test_device_cvs(uhf, corr, both):
    checks.tiny(uhf, 'ip', True, gpu=True, core=True, corr=corr, both=both)


@pytest.mark.parametrize('sector', ('ip', 'ea'))
def test_device_spin_partners(sector):
    checks.closed(sector, True, gpu=True, solver='rootwise')


def test_device_pi():
    mf = radc_triplet.reference('lih')
    a = ions.solve(mf, 'ea', 2, gpu=True, solver='lanczos')
    g, = cfg.analyze(a, (2,))
    assert g.indices == (1, 2) and all(x.amplitude is None for x in g.entries)
    assert_allclose(g.main+g.satellite, 2., atol=1.e-10)
    assert_allclose(np.sum(g.particle_weights)-np.sum(g.hole_weights), 2., atol=1.e-10)
    a.U = -a.U
    with pytest.raises(ValueError, match='eigenvectors'):
        cfg.analyze(a)
