"""CUDA checks for the electric quadratic response of CC2."""
import numpy as np
import pytest

from benchmarks import cc2_quadratic as bench
from electrolites.cc2_quadratic import hyperpolarizability, polarizability_derivative
from electrolites.cc2_response import CC2

cp = pytest.importorskip('cupy')
try:
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    HAVE_GPU = False
pytestmark = pytest.mark.skipif(not HAVE_GPU, reason='needs a GPU')


@pytest.mark.parametrize('name,solver,fit', [
    ('water', 'direct', None), ('nh2', 'direct', 'def2-svp-ri'),
    ('h4', 'krylov', None), ('nh2', 'krylov', 'def2-svp-ri')])
def test_response_and_derivatives(name, solver, fit):
    mf = bench.reference(name)
    frozen = bench.CASES[name][3]
    u, v = .062+.011j, .034+.014j
    cpu, gpu = [CC2(mf, frozen=frozen, solver=s, auxbasis=fit, device=device, tol=1.e-9)
                for device, s in [('cpu', 'direct'), ('gpu', solver)]]
    pair = [(0., 0.), (u, v), (v, u), (-u.conjugate(), -v.conjugate())]
    a, b = [hyperpolarizability(q, pair, derivatives=True) for q in (cpu, gpu)]
    assert b['backend'] == 'gpu' and b['solver'] == solver
    assert b['residual'] < 1.e-9 and b['unique_triples'] == 2
    for key in ('beta', 'dbeta_du', 'dbeta_dv'):
        np.testing.assert_allclose(b[key], a[key], atol=2.e-6, rtol=2.e-7)
    assert cp.get_array_module(gpu.cc.l2) is cp
    a, b = [polarizability_derivative(q, u) for q in (cpu, gpu)]
    for key in ('alpha', 'dalpha_dz'):
        np.testing.assert_allclose(b[key], a[key], atol=2.e-7, rtol=2.e-8)


def test_gpu_scf_and_one_electron():
    mf = bench.molecule('water', 'sto-3g')
    q = CC2(mf.to_gpu(), frozen=1)
    assert q.backend == 'gpu'
    a, b = [hyperpolarizability(x, (.04, .04), derivatives=True)
            for x in (CC2(mf, frozen=1), q)]
    np.testing.assert_allclose(b['dbeta_du'], a['dbeta_du'], atol=2.e-7, rtol=0.)
    assert max(max(r['errors']) for r in bench.spectrum(gpu=True)) < 2.e-9


def test_dark_bare_gap():
    mf = bench.reference('h4')
    cpu, gpu = [CC2(mf, device=d) for d in ('cpu', 'gpu')]
    w = float(cpu.cc.direct.gap[0])
    a, b = [hyperpolarizability(q, (w, .014), derivatives=True) for q in (cpu, gpu)]
    assert w in a['unfolded_shifts'] and w in b['unfolded_shifts']
    assert abs(a['dbeta_du']-b['dbeta_du']).max()/abs(a['dbeta_du']).max() < 2.e-6
