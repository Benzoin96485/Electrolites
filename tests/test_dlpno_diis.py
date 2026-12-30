"""Exercise DIIS with a nonnormal fixed point and a full history."""
from pathlib import Path

import numpy as np
import pytest

from electrolites.dlpno.ref_rhf import DIIS, _diis_evict


A = np.array([[1., 1.5], [-.25, 0.]])


def advance(diis, x, n):
    """A has spectral radius sqrt(3/8) but can transiently amplify errors."""
    for _ in range(n):
        y = A @ x
        x = diis.update(y, y-x)
    return x


def test_retain_new_residual():
    assert _diis_evict([1., 4., 2.]) == 1
    assert _diis_evict([1., 4., 5.]) == 0
    d = DIIS(2)
    x = advance(d, np.ones(2), 3)
    # The previous history would reject this point and return x again.
    assert np.linalg.norm(A @ x-x) > max(np.linalg.norm(e) for e in d.e)
    x = advance(d, x, 12)
    assert np.linalg.norm(x) < 1.e-11


@pytest.mark.parametrize('length', [0, 1])
def test_no_extrapolation(length):
    d = DIIS(length)
    np.testing.assert_allclose(advance(d, np.ones(2), 5), np.linalg.matrix_power(A, 5) @ np.ones(2))
    assert len(d.e) == len(d.x) == length


@pytest.mark.parametrize('storage', ['device', 'pinned', 'disk'])
def test_restart_new_residual(tmp_path, monkeypatch, storage):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('no GPU')
    from electrolites.dlpno.ccsd_gpu import _DeviceDIIS

    monkeypatch.setenv('DLPNO_DIIS_HOST', str(int(storage != 'device')))
    monkeypatch.setenv('DLPNO_DIIS_DISK', str(int(storage == 'disk')))
    monkeypatch.setenv('DLPNO_SCRATCH', str(tmp_path))
    monkeypatch.setattr(_DeviceDIIS, 'SEG', 1)
    path = tmp_path / 'saved'
    d = _DeviceDIIS(2)
    x = cp.ones(2)
    for _ in range(3):
        y = cp.asarray(A) @ x
        x = d.update(y, y-x)
    d.save(path, 1.)
    d.close()
    assert not _DeviceDIIS(1).load(path, 1., 2)
    d = _DeviceDIIS(2)
    assert d.load(path, 1., 2)
    assert d.host == (storage != 'device')
    assert (d.disk is not None) == (storage == 'disk')
    assert d._ids == [1, 2]
    for i in range(3, 15):
        y = cp.asarray(A) @ x
        x = d.update(y, y-x)
        assert i == d._ids[-1] and len(d.e) == len(d.x) == 2
        if i == 3:
            assert d._ids == [2, 3]
            d.save(path, 2.)
            assert sorted(p.name for p in path.glob('*.npy')) == [
                'e2.npy', 'e3.npy', 'x2.npy', 'x3.npy']
        if d.disk is not None:
            assert len(list(Path(d.disk).glob('*.npy'))) == 4
    assert float(cp.linalg.norm(x)) < 1.e-11
    d.close()
    assert not list(tmp_path.glob('diis_*'))
