"""Selective angular refinement in GPU4PySCF and fragment copies."""
import numpy as np
import pytest
from test_eda_ghost_grid import run

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('mode', ['selected', 'all'])
def test_device(mode):
    a = run(mode)
    b = run(mode, gpu=True)
    assert isinstance(b['dm_adduct'], cp.ndarray)
    assert b['fragments'][1]['mf'].grids.prune.elements == ({3} if mode == 'selected' else {1, 3})
    for k in ('interaction', 'electrostatic', 'orbital_ts', 'pauli'):
        np.testing.assert_allclose(b[k], a[k], rtol=0., atol=2.e-7)
