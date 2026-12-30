"""Device directional derivatives and projected curvatures."""
import numpy as np
import pytest
from scipy.linalg import expm

from benchmarks.ailft_curvature import generator
from electrolites import ailft_orbital as opt
from test_ailft_curvature import atomic
from test_ailft_orbital import check, molecule

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError
except RuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


@pytest.mark.parametrize('roots,df', [('all', False), ({1: 7, 0: 11}, True)])
def test_moving_frame(roots, df):
    mf, mo, cols = molecule()
    if df:
        mf = mf.density_fit(auxbasis='weigend')
    args = dict(roots=roots, core_holes=1, frozen=[2], weights=[.6, .4])
    host = opt.Problem(mf, mo, cols, 16, **args)
    dev = opt.Problem(mf, cp.asarray(mo), cols, 16, backend='gpu', **args)
    u = expm(.02*generator(mo.shape[1], 7, 0))
    k = np.array([generator(mo.shape[1], i, j) for i, j in [(8, 4), (11, 1), (11, 0)]])
    a = host.curvature(k.sum(axis=0), u)
    b = dev.curvature(cp.asarray(k.sum(axis=0)), cp.asarray(u))
    for key in ('energy', 'first', 'second', 'fixed_ci', 'response'):
        check(getattr(a, key), getattr(b, key), 1.e-8)
    check(host.projected_hessian(k, u), dev.projected_hessian(cp.asarray(k), u), 1.e-8)


def test_spin_degeneracy():
    mf, mo, cols = atomic()
    ks = [generator(9, i, 0) for i in range(4, 9)]
    a, b = (opt.Problem(mf, mo, cols, 16, backend=backend, roots='valence', core_holes=1)
            for backend in ('cpu', 'gpu'))
    check(a.projected_hessian(ks), b.projected_hessian(ks), 1.e-9)
    check(b.curvature(generator(9, 8, 6)).second, 0., 1.e-10)
