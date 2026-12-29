"""Resident CCSDTQ action, Newton steps and GPU4PySCF references."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf

try:
    import numba  # noqa: F401
    import cupy as cp
except ImportError:
    pytest.skip('CUDA CCSDTQ requires numba and cupy', allow_module_level=True)

from benchmarks import ccsdtq_orca as oracle
from electrolites._ccsdtq_ops import Projection
from electrolites._ccsdtq_space import Layout
from electrolites.ccsdtq import CCSDTQ

try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
pytestmark = pytest.mark.skipif(devices == 0, reason='no CUDA device')


@pytest.mark.parametrize(
    'nocc,nmo,order',
    [
        ((3, 2), (6, 6), 4),
        ((4, 4), (8, 8), 4),
        ((3, 5), (7, 8), 2),
        ((4, 3), (12, 12), 4),
        ((4, 0), (8, 8), 4),
    ],
)
def test_real_gathers(nocc, nmo, order):
    layout = Layout(nocc, nmo, order)
    rng = np.random.default_rng(102)

    def symmetric(n, tails=()):
        a = rng.normal(scale=0.07, size=(n, n, *tails))
        return a + a.swapaxes(0, 1)

    fock = [symmetric(n) for n in nmo]
    factors = [symmetric(n, (15,)) for n in nmo]
    eri = [np.einsum('ijx,klx->ijkl', factors[a], factors[b]) for a, b in ((0, 0), (0, 1), (1, 1))]
    t, x = rng.normal(scale=0.009, size=(2, layout.rows))
    t[0] = x[0] = 0.0
    cpu = Projection(layout, fock, eri, np)
    gpu = Projection(layout, fock, eri, cp)
    a, b = cpu.evaluate(t)
    c, d = gpu.evaluate(cp.asarray(t))
    j = cpu.derivative(a, b, x)
    k = gpu.derivative(c, d, cp.asarray(x))
    for ref, test in zip((a, b, j), (c, d, k)):
        assert isinstance(test, cp.ndarray)
        assert_allclose(test.get(), ref, atol=3e-13, rtol=0)


@pytest.mark.parametrize('name', ['h6', 'h6_plus', 'nh2_all', 'h8'])
def test_native_cuda_solver(name):
    mf = oracle.reference(name)
    cpu, cuda = [CCSDTQ(mf, device=device) for device in ('cpu', 'cuda')]
    cpu.run()
    cuda.newton_after = 0
    cuda.conv_tol, cuda.conv_tol_residual = 1e-13, 1e-12
    cuda.run()
    assert cuda.converged and cpu.converged
    assert cuda.residual_norm < 1e-12
    assert_allclose(cuda.e_tot, cpu.e_tot, atol=3e-10, rtol=0)
    assert_allclose(cuda.amplitudes, cpu.amplitudes, atol=1e-8, rtol=0)
    assert cuda.estimate().device_mb > 0
    assert cpu.estimate().device_mb == 0


@pytest.mark.parametrize('name', ['h6', 'nh2'])
@pytest.mark.parametrize('fit', [None, 'cc-pvdz-ri'])
def test_gpu4pyscf_reference(name, fit):
    pytest.importorskip('gpu4pyscf')
    mol = oracle.molecule(name)
    cls = scf.UHF if mol.spin else scf.RHF
    mf = cls(mol).to_gpu()
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
    nf = oracle.CASES[name][3]
    a = CCSDTQ(mf, nf, auxbasis=fit).run()
    b = CCSDTQ(oracle.reference(name), nf, auxbasis=fit).run()
    assert a.converged and b.converged
    assert a.device == 'cuda'
    assert_allclose(a.e_tot, b.e_tot, atol=5e-9, rtol=0)


@pytest.mark.parametrize('fit', [None, 'cc-pvdz-ri'])
def test_gpu4pyscf_rohf(fit):
    pytest.importorskip('gpu4pyscf')
    mol = oracle.molecule('nh2')
    cpu, gpu = scf.ROHF(mol), scf.ROHF(mol).to_gpu()
    result = []
    for mf in cpu, gpu:
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
        calc = CCSDTQ(mf, frozen=1, auxbasis=fit).run()
        assert calc.reference == 'ROHF' and calc.converged
        result.append(calc.e_tot)
    assert calc.device == 'cuda'
    assert_allclose(*result, atol=5e-9, rtol=0)


def test_cuda_budget_before_transformation(monkeypatch):
    from types import SimpleNamespace

    mf = oracle.reference('h6')
    calc = CCSDTQ(mf, device='cuda')
    pool = SimpleNamespace(free_bytes=lambda: 0, get_limit=lambda: 0)
    monkeypatch.setattr(cp, 'get_default_memory_pool', lambda: pool)
    monkeypatch.setattr(cp.cuda.runtime, 'memGetInfo', lambda: (1, 100))
    with pytest.raises(MemoryError, match='CUDA arrays'):
        calc.build()
