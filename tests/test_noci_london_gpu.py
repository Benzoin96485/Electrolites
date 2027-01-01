"""Host, GPU and complex spherical comparisons for moving magnetic bases."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import noci_london as ref, spinor_london as spherical
from electrolites import spinor_noci as ci, x2c_spinor as sp

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('exact', [True, False])
def test_signed_response(exact):
    row = ref.check(exact=exact, gpu=True)
    assert row['energy'] < 2.e-13
    assert row['maximum'] < 2.e-11
    assert row['finite'] < 2.e-9


@pytest.fixture(scope='module')
def pair():
    m = spherical.system('li')
    # Match the same stationary point including a spin curvature below
    # 6e-9 Eh. The two backends still solve the SCF independently.
    states = [sp.solve(m, light_speed=16., conv_tol=1.e-13, conv_tol_grad=5.e-13, gpu=g)
              for g in (False, True)]
    return [ci.solve(x, rotations=[[0., np.pi/2., 0.], [-np.pi/2., 0., 0.]]) for x in states]


def test_same_vectors(pair):
    a, b = pair
    same = replace(a, _system=b._system, generators=cp.asarray(a.generators),
                   embedding=cp.asarray(a.embedding), _cofactors=cp.asarray(a._cofactors))
    opts = dict(gauge='london', balance='rmb')
    assert_allclose(a.zeeman(**opts), same.zeeman(**opts), rtol=0., atol=2.e-12)


@pytest.mark.parametrize('gauge,balance', [('common', 'rmb'), ('london', 'rkb'),
                                            ('london', 'rmb')])
def test_doublets_and_thermal_response(pair, gauge, balance):
    a, b = pair
    opts = dict(gauge=gauge, balance=balance)
    assert isinstance(b.generators, cp.ndarray)
    assert a.rank == b.rank
    x, y = [p.doublet(atoms=[1], **opts) for p in (a, b)]
    assert_allclose(x.g, y.g, atol=1.e-9, rtol=0.)
    assert_allclose(x.hyperfine[0].A, y.hyperfine[0].A, atol=1.e-6, rtol=0.)
    ma, mb = [p.magnetic_response(18., (.3, .07, .52), **opts) for p in (a, b)]
    assert_allclose(ma.moment_mu_b, mb.moment_mu_b, atol=1.e-9, rtol=0.)
    assert_allclose(ma.susceptibility_cm3_mol, mb.susceptibility_cm3_mol, atol=1.e-9, rtol=0.)
