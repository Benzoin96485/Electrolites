"""Accelerated field equations and Cartesian force derivatives."""
import numpy as np
import pytest

from benchmarks.moist_hessian import build
from electrolites import moist_electric as electric
from test_moist_electric import molecule

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('spin,opts', [
    (0, dict(model='dpcm', cavity='ISWIG', point=True)),
    (0, dict(model='slic', cavity='DROP', fit=True)),
    (1, dict(model='slic', cavity='SWIG', point=True, fit=True, xc='pbe')),
    (0, dict(model='iefpcm', cavity='ISWIG', xc='pbe0', fit=True)),
    (0, dict(model='mix', cavity='DROP', point=True)),
])
def test_tensors(spin, opts, monkeypatch):
    mol = molecule(spin)
    cpu = build(mol, **opts)
    gpu = build(mol, gpu=True, **opts)
    fixed = gpu.with_solvent.hess(gpu.make_rdm1())
    assert isinstance(fixed, np.ndarray)
    np.testing.assert_allclose(fixed, cpu.with_solvent.hess(cpu.make_rdm1()),
                               atol=1.e-6, rtol=0.)
    ref = electric.raman_response(cpu)
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    from electrolites import _polar_response as polar
    calls = []
    source = polar._solve

    def record(aop, b, xp, tol, max_cycle):
        assert xp is cp and isinstance(b, cp.ndarray)
        calls.append(len(b))
        return source(aop, b, xp, tol, max_cycle)

    monkeypatch.setattr(polar, '_solve', record)
    got = electric.raman_response(gpu)
    check = electric.analyze(gpu)
    assert calls == [3, 6, 3]
    assert got['backend'] == 'gpu' and got['second_residual'] < 2.e-8
    assert got['translation'] < 1.e-6 and got['stencil_evaluations'] == 0
    for key in ('polarizability', 'hyperpolarizability', 'derivative'):
        assert isinstance(got[key], np.ndarray)
        np.testing.assert_allclose(got[key], ref[key], atol=2.e-5, rtol=0.)
    np.testing.assert_allclose(check['hyperpolarizability'], got['hyperpolarizability'],
                               atol=3.e-7, rtol=0.)
