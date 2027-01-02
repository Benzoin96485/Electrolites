"""Total HF-3c force constants with moving scalar ECPs."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

pytest.importorskip('pyscf.dispersion')

from benchmarks import minix_ecp_fd as points  # noqa: E402
from benchmarks import minix_ecp_hessian as bench  # noqa: E402
from benchmarks.minix_ecp_hessian_orca import DATA, tasks  # noqa: E402
from electrolites._scalar_ecp import ScalarECPHess  # noqa: E402


def test_archive():
    data = json.loads(DATA.read_text())['rows']
    original = json.loads(points.DATA.read_text())['rows']
    keys = {(k, t) for k, t, _ in tasks()}
    assert len(keys) == 48 and set(data) == set(points.PROBES)
    assert {(k, t) for k in data for t in data[k]} == keys
    for key, tag in keys:
        row = data[key][tag]
        assert abs(row['total']-original[key]['points'][tag]) < 1.e-8
        assert np.shape(row['gradient']) == np.shape(original[key]['gradient'])
        assert np.isfinite(row['gradient']).all()


@pytest.mark.parametrize('key', list(points.PROBES))
def test_native_displacements(key):
    mf = bench.reference(key)
    driver = mf.Hessian()
    assert isinstance(driver, ScalarECPHess)
    assert not isinstance(mf.undo_3c().Hessian(), ScalarECPHess)
    h = driver.kernel()
    errors = bench.invariance(mf, h)
    assert max(errors.values()) < 5.e-7, errors
    for atom in points.PROBES[key]:
        row = h[atom, :, 2]
        a, b = bench.native(key, atom), bench.native(key, atom, .002)
        assert_allclose(a, b, atol=2.e-7, rtol=0.)
        if key == 'orca7_rnhe':
            # The original gradient lacks the Rn partner of the He gCP term.
            gcp = bench.gcp_rows(mf.mol, atom)
            assert abs(a[:, 2].sum()) > 2.e-6
            assert_allclose(a.sum(axis=0), -gcp[0], atol=2.e-9, rtol=0.)
            a[0] += gcp[0]
        assert_allclose(row, a, atol=7.e-7, rtol=0.)
    if key in ('orca7_xef2', 'orca7_pbh3', 'orca7_poh2', 'orca7_rnhe'):
        assert bench.displaced(key, h) < 5.e-7


@pytest.mark.parametrize('key', ['orca7_xef2', 'orca7_pbh3', 'def2_xef2'])
def test_gpu_hessian(key):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    from electrolites._scalar_ecp import DeviceScalarECPHess

    mf = bench.reference(key, gpu=True)
    cpu = bench.reference(key)
    table = mf.mol._ecpbas.copy()
    driver = mf.Hessian()
    assert isinstance(driver, DeviceScalarECPHess)
    assert not isinstance(mf.undo_3c().Hessian(), DeviceScalarECPHess)
    h = cp.asnumpy(driver.kernel())
    assert_allclose(h, cpu.Hessian().kernel(), atol=2.e-7, rtol=0.)
    assert_allclose(cp.asnumpy(mf.nuc_grad_method().kernel()),
                    cpu.nuc_grad_method().kernel(), atol=2.e-7, rtol=0.)
    assert_allclose(table, mf.mol._ecpbas, rtol=0., atol=0.)
    assert driver.mol is mf.mol
