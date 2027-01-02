"""Gradient of the UKS local-pair energy with ECPs and exact exchange."""
import numpy as np
import pytest

from benchmarks import dlpno_uks_grad as b


def compare(err):
    assert err['translation'] < 1.e-9
    assert err['subset'] < 1.e-10
    assert err['total'] < 1.e-7
    assert err.get('unexplained', err['total']) < 1.e-9
    if 'second' in err:
        assert err['second'] < 1.e-9


@pytest.mark.parametrize('name,xc,fit', b.CASES)
def test_energy(name, xc, fit):
    compare(b.evaluate(name, xc, fit))


def test_mixed_exchange():
    mol = b.ecp.molecule('mgh')
    mf = b.solve(mol, 'cam-b3lyp', 'J')
    mp = b.DLPNO_UMP2(mf, auxbasis=b.ecp.AUX, frozen_core=False, **b.f.TIGHT)
    mp.kernel()
    old = mf.with_df
    g = mp.nuc_grad_method().kernel()
    assert mf.with_df is old
    assert mf.only_dfj
    assert np.isfinite(g).all()
    assert np.max(abs(g-mp.nuc_grad_method(grid_response=False).kernel())) > 1.e-5


@pytest.mark.parametrize('name,xc,fit', [b.CASES[i] for i in (1, 4, 5, 7)])
def test_gpu(name, xc, fit):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('requires CUDA')
    compare(b.evaluate(name, xc, fit, gpu=True))
