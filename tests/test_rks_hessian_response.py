"""The local MGGA SCF Hessian response must also work without fastxchess."""
import pytest
from pyscf import gto

from benchmarks.rks_hessian_response import WATER, build, probe, products


@pytest.fixture(scope='module')
def water():
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('requires CUDA')
    pytest.importorskip('gpu4pyscf')
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


def test_same_orbitals(water):
    result = products(build(water, 'vacuum', gpu=True), 4)
    # The native path need not race on every trial, release or device.
    assert result['local']['drift'] < 1.e-10
    assert result['local']['vs_cpu'] < 1.e-7
    assert max(result['batch'], result['scale']) < 1.e-9


@pytest.mark.parametrize('case,fixed,fit,xc', [
    ('pv', False, True, 'tpss'),
    ('gost', False, False, 'tpss'),
    ('pcm', False, True, 'tpss'),
    ('draco', False, True, 'tpss'),
    ('gost', True, True, 'tpss'),
    ('pcm', True, True, 'tpss'),
    ('gost', False, True, 'tpssh'),
    ('pv', True, False, 'tpss'),
    ('gost', False, True, 'r2scan'),
])
def test_embedded_hessian(water, case, fixed, fit, xc):
    result = probe(water, case, fixed=fixed, fit=fit, xc=xc)
    assert result['residual'] < 1.e-9
    assert result['repeat'] < 5.e-9
    assert result['vs_cpu'] < 1.e-8
    # SCF energy noise is divided by h^2 with a ten-point fixed-grid test.
    assert result['energy'] < (8.e-6 if fixed else 2.e-6)
    assert result['gradient'] < 5.e-7
