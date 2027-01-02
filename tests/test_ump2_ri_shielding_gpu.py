"""SCF, orbital and spin-component response with fitted references on a GPU."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.ump2_ri_shielding import AUX, POINT, mag
from tests.test_ump2_ri_shielding import B2PLYP, LDA, RSX, TPSS, solve

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.fixture(scope='module', autouse=True)
def gpu_backend():
    from electrolites import fastdfj, xc_omega  # noqa: F401
    xc_omega.apply()


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc,spin', [(None, 0), (None, 1), (LDA, 1), (B2PLYP, 1),
                                     (TPSS, 1), ('camb3lyp', 1), (RSX, 0)])
def test_device(only, xc, spin):
    mf = solve(only, xc, spin)
    gpu = mf.to_gpu()
    assert bool(gpu.only_dfj) == only
    opts = dict(auxbasis=AUX, frozen=1, c_os=1.2, c_ss=.4)
    for probes in [dict(atoms=[1, 0], magnetization={0: 2.5}),
                   dict(origin='charge', points=[POINT, POINT+.3], magnetization={1: 1.3})]:
        a, b = (mag.shielding(f, **opts, **probes) for f in (mf, gpu))
        assert b['backend'] == 'gpu'
        assert np.array_equal(a['magnetization_exponents'], b['magnetization_exponents'])
        for key in ('scf', 'corr', 'scf_dia', 'corr_dia', 'corr_para', 'total'):
            assert_allclose(a[key], b[key], atol=8.e-5, rtol=1.e-8)


def test_double_hybrid():
    from electrolites.dhdft import DoubleHybrid

    m = solve(False, B2PLYP, 0).mol
    obj = DoubleHybrid(m, 'B2PLYP', density_fit=True, frozen=1, ri_auxbasis=AUX)
    mf = obj._scf
    mf.grids.atom_grid, mf.grids.prune = (20, 50), None
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
    obj.kernel()
    x = mag.shielding(obj, magnetization={1: 1.5})
    y = mag.shielding(mf, frozen=1, auxbasis=AUX, c_os=.27, c_ss=.27, magnetization={1: 1.5})
    assert mf.with_df is not None and x['backend'] == 'gpu'
    assert_allclose(x['total'], y['total'], atol=1.e-7, rtol=0.)
    assert abs(x['e_corr']-obj.e_corr) < 1.e-9
