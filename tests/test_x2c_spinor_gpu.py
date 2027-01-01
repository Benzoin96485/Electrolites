"""CPU and device checks in the same spatial spin frame."""
from dataclasses import replace

import pytest
from numpy.testing import assert_allclose

from benchmarks import x2c_spinor as bench
from electrolites import x2c_spinor as sp


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


def test_device_integrals(device):
    row = bench.integrals(bench.molecule('cluster'), gpu=True)
    assert max(row['maximum'], row['h'], row['overlap']) < 5.e-12


@pytest.mark.parametrize('label', ['pair', 'one', 'water', 'lih'])
def test_stationary_density(device, label):
    m = bench.molecule(label)
    kw = dict(field=(.01, -.02, .02), light_speed=12. if label in ('one', 'pair') else None)
    x = sp.solve(m, **kw)
    y = sp.solve(m, gpu=True, **kw)
    assert y.backend == 'gpu'
    assert isinstance(y._system.g.ss[1], device.ndarray)
    assert_allclose(y.e_tot, x.e_tot, atol=2.e-10, rtol=0.)
    for key in ['hcore', 'fock', 'density', 'large', 'small', 'rkb_density']:
        a = getattr(y, key)
        assert isinstance(a, device.ndarray)
        assert_allclose(a.get(), getattr(x, key), rtol=0., atol=8.e-8)
    assert_allclose(y.dipole(), x.dipole(), atol=3.e-8, rtol=0.)
    assert_allclose(y.efg([0])[0]['V'], x.efg([0])[0]['V'], atol=2.e-8, rtol=0.)
    assert_allclose(y.gradient(), x.gradient(), atol=5.e-8, rtol=0.)
    assert isinstance(y.project(y.rkb_density), device.ndarray)
    assert isinstance(sp.time_reversal(y.density), device.ndarray)


def test_newton_and_schur(device):
    kw = dict(light_speed=12., field=(.01, -.02, .02), conv_tol=1.e-13, conv_tol_grad=2.e-10)
    m = bench.molecule('cluster')
    x, y = [sp.solve(m, gpu=gpu, **kw) for gpu in (False, True)]
    assert x.newton_steps and y.newton_steps
    assert_allclose(y.e_tot, x.e_tot, rtol=0., atol=1.e-11)
    s = y.stability()
    assert s['unstable'] == 1
    # The two 10^-8 Eh spin modes amplify roundoff in the SCF density.
    # Compare the entire spectrum on one density, then compare independent
    # solutions with a separate absolute test on the soft modes.
    same = replace(x, rkb_density=y.rkb_density.get()).stability()
    assert_allclose(s['electronic'], same['electronic'], rtol=0., atol=1.e-11)
    ref = x.stability()['electronic']
    assert_allclose(s['electronic'][:2], ref[:2], rtol=0., atol=1.e-12)
    assert_allclose(s['electronic'], ref, rtol=5.e-10, atol=1.e-10)
    a = y.stabilize(conv_tol_grad=2.e-10)
    assert a['state'].backend == 'gpu' and a['curvature']['unstable'] == 0
    assert_allclose(a['state'].e_tot, -3.24848818523596, atol=1.e-11, rtol=0.)
    with pytest.raises(MemoryError):
        y.stability(max_memory=.001)


def test_device_saddle_choice(device):
    from benchmarks.spinor_london import system

    states = [sp.solve(system('li'), light_speed=16., gpu=g, conv_tol=1.e-13, conv_tol_grad=5.e-13)
              for g in (False, True)]
    a, b = [x.stabilize(conv_tol_grad=5.e-12) for x in states]
    assert b['curvature']['unstable'] == 0 and b['state'].backend == 'gpu'
    trials = b['history'][0]['trial_changes']
    assert len(trials) == 2
    assert_allclose(trials, a['history'][0]['trial_changes'], atol=2.e-11, rtol=0.)
    assert_allclose(b['state'].e_tot, -8.10083994482737, atol=2.e-12, rtol=0.)
    assert_allclose(b['state'].gradient(), a['state'].gradient(), atol=2.e-9, rtol=0.)
