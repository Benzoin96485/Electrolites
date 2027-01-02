"""Analytic second derivatives of standalone RHF local MP2."""
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import dlpno_mp2_second as bench
from electrolites import dlpno_field
from electrolites.dlpno._second import Jet
from electrolites.dlpno._second_mp2 import _retained_space


@pytest.mark.parametrize('fitted', [False, True, 'J'])
def test_complete_spaces(fitted):
    assert max(bench.canonical(fitted=fitted)) < 1.e-8


@pytest.mark.parametrize('case', bench.CASES)
def test_local_components(case):
    h, delta = bench.displaced(case)
    assert delta[0].max() < 2.e-8
    assert delta[1, :-1].max() < 5.e-7
    assert delta[1, -1] < 1.e-5
    if case == 'truncated':
        assert abs(h.components['pno_trunc'][0, 0]) > .001
        assert len(set(h.diagnostics[0]['ranks'])) > 1
        assert h.diagnostics[0]['mp2']['response_residual'] < 1.e-9
    elif case == 'eliminated':
        assert abs(h.components['sc_lmp2'][0, 0]) > .01
    elif case == 'distant':
        assert abs(h.components['dipole'][0, 0]) > 1.e-5
    else:
        assert 'mp2' not in h.diagnostics[0]


def test_mixed_origin_and_density():
    mf = bench.system(basis='sto-3g')
    d = bench.solve(mf, bench.TRUNC, frozen=False)
    r = mf.mol.intor('int1e_r', comp=3)
    s = mf.get_ovlp()
    a = dlpno_field.hessian(d)
    assert len(a.diagnostics) == 6
    assert_allclose(a.total, a.total.T, atol=0., rtol=0.)
    v = np.array([.74, .2, -.31])
    b = dlpno_field.hessian(d, np.stack([np.einsum('x,xij->ij', v, r), s]))
    assert_allclose(b.total[0, 0], v @ a.total @ v, rtol=0., atol=1.e-8)
    assert_allclose(b.total[1], 0., rtol=0., atol=1.e-8)
    assert_allclose(b.gradient, [v @ a.gradient, mf.mol.nelectron], rtol=0., atol=1.e-8)
    for k in a.components:
        assert_allclose(b.components[k][0, 0], v @ a.components[k] @ v, rtol=0., atol=1.e-8)


def _device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.is_available():
            pytest.skip('no device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    from electrolites.dlpno_mp2 import DLPNO_MP2
    return DLPNO_MP2


def test_gpu_public_driver():
    DLPNO_MP2 = _device()
    mf = bench.system(basis='sto-3g')
    ref = bench.solve(mf, bench.TRUNC)
    job = DLPNO_MP2(mf, auxbasis=bench.AUX, c_lmo=ref.orb.C_lmo, **bench.COMMON, **bench.TRUNC)
    assert_allclose(job.polarizability(), -dlpno_field.hessian(ref).total, atol=1.e-10, rtol=0.)
    assert job.solver is not None and 'tot' in job.e


def test_coupling_boundary(monkeypatch):
    monkeypatch.setitem(bench.CASES, 'edge', (bench.WATER, dict(bench.TRUNC, F_CUT=1.e-5)))
    with pytest.raises(ValueError, match='Fock coupling'):
        bench.displaced('edge', step=4.e-4)


def test_moving_projector():
    rng = np.random.default_rng(17)
    w = np.array([.7, .7, .1, .1])
    d, h = rng.normal(size=(2, 4, 4))
    a = Jet(np.diag(w), d+d.T, h+h.T)
    u = _retained_space(a, w, np.eye(4), 2)
    p = u @ u.T

    def exact(t):
        z = np.linalg.eigh(a.v + t*a.d + .5*t*t*a.h)[1][:, -2:]
        return z @ z.T

    step = .0002
    z, b = exact(step), exact(-step)
    c, d = exact(2*step), exact(-2*step)
    assert_allclose(p.d, (8*(z-b)-c+d)/(12*step), rtol=0., atol=1.e-8)
    assert_allclose(p.h, (16*(z+b)-c-d-30*p.v)/(12*step**2), rtol=0., atol=1.e-6)
    with pytest.raises(ValueError, match='degenerate'):
        _retained_space(a, w, np.eye(4), 1)
    q = _retained_space(a, w, np.eye(4), 4)
    assert_allclose(q.h, 0., atol=0.)


def test_invalid():
    mf = bench.system(basis='sto-3g')
    d = bench.solve(mf, bench.TRUNC)
    s = mf.get_ovlp()
    for ops in (s*1j, np.triu(s), [np.nan], [], s[:, 1:]):
        with pytest.raises(ValueError):
            dlpno_field.hessian(d, ops)
    for kw in (dict(backend='cuda'), dict(energy_tolerance=np.inf)):
        with pytest.raises(ValueError):
            dlpno_field.hessian(d, **kw)
    d.e['pno_trunc'] += 1.e-4
    with pytest.raises(RuntimeError, match='energy differs'):
        dlpno_field.hessian(d, s)
    with pytest.raises(NotImplementedError, match='dense'):
        dlpno_field.hessian(SimpleNamespace(integral_backend='local'))
    d.fragment_plan = SimpleNamespace()
    with pytest.raises(NotImplementedError, match='without fragments'):
        dlpno_field.hessian(d, s)
    d.fragment_plan = None
    d.localizer = 'pm'
    with pytest.raises(NotImplementedError, match='Boys'):
        dlpno_field.hessian(d, s)


def test_gpu_replay():
    DLPNO_MP2 = _device()
    mf = bench.system()
    cpu = bench.solve(mf, bench.TRUNC)
    a = dlpno_field.hessian(cpu)
    job = DLPNO_MP2(mf, auxbasis=bench.AUX, c_lmo=cpu.orb.C_lmo, **bench.COMMON, **bench.TRUNC)
    job.kernel()
    assert abs(job.e['lmp2']-cpu.e['lmp2']) < 1.e-8
    b = dlpno_field.hessian(job, backend='cupy')
    for k in a.components:
        assert_allclose(b.components[k], a.components[k], atol=2.e-7, rtol=0.)
        assert_allclose(b.gradients[k], a.gradients[k], atol=2.e-8, rtol=0.)
