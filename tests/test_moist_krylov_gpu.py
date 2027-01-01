"""Host direct versus GPU iterative charges, adjoints, gradients and AO response."""
import numpy as np
import pytest

from electrolites import moist
from test_moist_krylov import MODELS, system, props

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('model,kw', MODELS)
@pytest.mark.parametrize('storage', ['dense', 'matrix_free'])
def test_device_solves(model, kw, storage):
    mol, dm = system()
    options = dict(lebedev_order=7, cavity='ISWIG', **kw)
    s = moist.Continuum(mol, model, **options)
    t = moist.Continuum(mol, model, solver='iterative', solver_restart=18, solver_block_size=12,
                        solver_tol=1.e-11, storage=storage, **options).to_gpu()
    assert t._xp is cp and t.storage == storage and t.solver == 'iterative'
    ref = props(s, dm)
    got = props(t, dm)
    for a, b in zip(ref, got):
        np.testing.assert_allclose(a, b, atol=3.e-8, rtol=0.)
    v, vn = t._fields
    assert isinstance(t.model.charges(v, vn), cp.ndarray)
    assert t.solver_info['solves'] and t.solver_info['max_relative_residual'] <= t.solver_tol
    back = t.to_cpu()
    assert back.settings() == t.settings()
