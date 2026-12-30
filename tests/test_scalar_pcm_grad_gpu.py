"""Scalar-relativistic equilibrium PCM on native and converted references."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import scalar_pcm_grad as demo

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def check(host, device, directions, monkeypatch):
    assert isinstance(device.mo_coeff, cp.ndarray)
    old = device.with_solvent
    cache = old._intermediates
    equilibrium = old.equilibrium_solvation
    reference = demo.response(host, directions=directions)
    with monkeypatch.context() as m:
        def forbid(*args):
            pytest.fail('unexpected CPU conversion')
        # Patch the class. Restoring a bound instance method would make
        # undo_solvent() copy it into the vacuum view and recurse at to_cpu().
        m.setattr(type(device), 'to_cpu', forbid)
        actual = demo.response(device, directions=directions)
    assert old._intermediates is cache
    assert old.equilibrium_solvation == equilibrium
    for a, b in zip(reference, actual, strict=True):
        assert a['solvent'] == b['solvent']
        assert b['backend'] == 'gpu' and b['response_residual'] < 1.e-8
        assert a.keys() == b.keys()
        for key in ('dV', 'drho0', 'dA', 'dA_antisym', 'drho_spin'):
            if key in a:
                p = a['prefactor'] if key.startswith('dA') else 1.
                assert_allclose(a[key]/p, b[key]/p, atol=5.e-8, rtol=0)


@pytest.mark.parametrize('label', demo.CASES)
def test_native(label, monkeypatch):
    opts = demo.CASES[label]
    host = demo.solve(0., **opts)
    device = demo.solve(0., gpu=True, **opts)
    assert_allclose(host.e_tot, device.e_tot, atol=3.e-9, rtol=0)
    check(host, device, demo.ref.DIRECTION, monkeypatch)


@pytest.mark.parametrize('label', ['nh2-x2c', 'h2o-dkh2', 'nh2-fit'])
def test_converted(label, monkeypatch):
    host = demo.solve(0., **demo.CASES[label])
    device = host.to_gpu()
    check(host, device, None, monkeypatch)
    assert 'to_cpu' not in vars(device)
    back = device.to_cpu()
    assert isinstance(back.mo_coeff, np.ndarray)
    check(back, device, np.stack([demo.ref.DIRECTION, -2.*demo.ref.DIRECTION]), monkeypatch)


def test_frozen_and_stale():
    x = demo.solve(0., gpu=True)
    p = x.with_solvent
    p.frozen_dm0_for_finite_difference_without_response = x.make_rdm1()
    with pytest.raises(ValueError, match='frozen'):
        demo.response(x)
    p.frozen_dm0_for_finite_difference_without_response = None
    p.radii_table = p.radii_table.copy()
    p.radii_table[7] *= 1.1
    with pytest.raises(ValueError, match='PCM'):
        demo.response(x)
