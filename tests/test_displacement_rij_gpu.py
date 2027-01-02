"""Fitted Coulomb profiles on device against displaced CPU SCF densities."""
import pytest

from benchmarks.displacement_rij import check

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('label,xc,pcm,channel', [
    ('water', None, None, 'total'), ('nh2', 'pbe0', None, 'spin'),
    ('nh2', None, 'C-PCM', 'total'), ('uhf1', None, None, 'total'),
    ('nah', None, None, 'total')])
def test_device(label, xc, pcm, channel):
    r = check(label, xc, pcm, channel=channel, gpu=True)
    assert r['electrons'] < 2.e-10
    assert max(r[k] for k in ('charge', 'density', 'moment', 'dipole') if k in r) < 2.e-7
