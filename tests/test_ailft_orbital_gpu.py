"""Check device MO contractions, pure-spin eigenspaces, optimization and fit."""
import numpy as np
import pytest
from pyscf import scf

from benchmarks.ailft_orbital import closed, start
from electrolites import ailft_orbital as opt
from test_ailft_orbital import check, molecule

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError
except RuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


@pytest.mark.parametrize('roots', ['all', {1: 7, 0: 11}])
@pytest.mark.parametrize('df', [False, True])
def test_gradient(roots, df):
    mf, mo, cols = molecule()
    if df:
        mf = mf.density_fit(auxbasis='weigend')
    options = dict(roots=roots, core_holes=1, frozen=[0, 2], weights=[.6, .4])
    cpu = opt.Problem(mf, mo, cols, 16, **options)
    gpu = opt.Problem(mf, cp.asarray(mo), cols, 16, **options, backend='gpu')
    assert isinstance(gpu._ints.g, cp.ndarray)
    a, b = cpu.evaluate(), gpu.evaluate(cp.eye(mo.shape[1]))
    check(a.energy, b.energy, 1.e-10)
    check(a.gradient, b.gradient, 1.e-9)
    check(a.average.dm1, b.average.dm1, 1.e-10)
    check(a.average.dm2, b.average.dm2, 1.e-9)


@pytest.mark.parametrize('roots,df', [('all', False), ('valence', True)])
def test_nif2(roots, df):
    mf, mo, indices, _ = start('NiF2')
    if df:
        mf = scf.ROHF(mf.mol).density_fit(auxbasis='weigend')
    cols = {k: indices[k] for k in ('3s', '3p', '3d')}
    fixed = closed(mf, mo, cols)
    runs = []
    for backend in ('cpu', 'gpu'):
        p = opt.Problem(mf, mo, cols, 16, backend=backend, frozen=fixed,
                        core_holes=1, roots=roots)
        result = p.optimize()
        x = result.point
        assert x.grad_norm <= 1.e-6
        assert x.energy < result.history[0][0]-1.e-5
        check(x.mo_coeff[:, fixed], mo[:, fixed])
        assert result.field.casci.rank == 52
        for s, k in x.average.counts.items():
            e = result.field.casci.energies[s][:k].mean()
            check(x.ecore+x.average.spin_energy[s], result.field.ecore+e, 2.e-8)
        runs.append(result)
    a, b = runs
    check(a.point.energy, b.point.energy, 5.e-10)
    # Check the device stationary frame on the host as well, without
    # assuming the line search took the same number of steps.
    host = opt.Problem(mf, mo, cols, 16, frozen=fixed, core_holes=1, roots=roots)
    check(host.evaluate(b.point.rotation).gradient, b.point.gradient, 2.e-9)
