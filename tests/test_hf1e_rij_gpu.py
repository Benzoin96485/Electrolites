"""RI-J one-electron field response with a transferred density."""
import pytest

from benchmarks.hf1e_rij import check


cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('label,only', [
    ('uhf1', True), ('core', True), ('uhf1', False), ('uhf1', None)])
def test_spectral(label, only):
    row = check(gpu=True, label=label, only=only)
    assert max(row['errors'].values()) < 2.e-8
    if label == 'uhf1' and only:
        assert row['field_alpha'] < 5.e-8
        assert row['field_beta'] < 2.e-6
