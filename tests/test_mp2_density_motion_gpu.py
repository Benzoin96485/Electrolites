"""MP2 spatial response on the device and energy differences on the host."""
import numpy as np
import pytest

from benchmarks import mp2_density_motion as bench
from benchmarks.mp2_vcd import solve
from benchmarks.spinor_hessian import molecule
from electrolites import mp2_density_motion as md

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('frozen,label', [(1, 'water'), (0, 'HeH'), (0, 'cart'), (1, 'LiH')])
@pytest.mark.parametrize('corr', [True, False])
def test_device(frozen, label, corr):
    mol = molecule(label)
    mf = solve(mol)
    v = np.random.default_rng(27).normal(size=(3, mol.natm, 3))
    z = np.linspace(-.4, 1.1, 101)
    kw = dict(frozen=frozen, correlation_only=corr)
    a, b = md.nuclear(mf, v, **kw), md.nuclear(mf.to_gpu(), cp.asarray(v), **kw)
    assert isinstance(b.density, cp.ndarray) and isinstance(b.derivative, cp.ndarray)
    np.testing.assert_allclose(b.derivative.get(), a.derivative, atol=2.e-9, rtol=0.)
    host, gpu = [r.project(z, bond=(0, 1), fractional=True) for r in (a, b)]
    np.testing.assert_allclose(host.derivative.charge, gpu.derivative.charge, atol=1.e-9)
    np.testing.assert_allclose(host.dipole, gpu.dipole, atol=1.e-9)
    c, d = [md.electric(s, z, order=3, axis=(.3, .6, -.1), **kw) for s in (mf, mf.to_gpu())]
    for name in ('reference', 'first', 'second', 'third'):
        left, right = getattr(c, name), getattr(d, name)
        for k in ('charge', 'density', 'electrons', 'first_moment'):
            np.testing.assert_allclose(getattr(left, k), getattr(right, k), atol=2.e-8, rtol=1.e-10)


@pytest.mark.parametrize('label,frozen', [('water', 1), ('HeH', 0)])
def test_probe(label, frozen):
    r = bench.check(label, frozen, gpu=True)
    for key in ('total', 'correlation'):
        assert r[key]['motion'] < 1.e-7
        assert r[key]['first'] < 1.e-7
        assert r[key]['second'] < 1.e-4
        assert r[key]['third'] < .01


def test_mutated_nuclear_shape():
    # set_nuc_mod changes the libcint data without setting mol.nucmod.
    mol = molecule('HeH')
    mol.set_nuc_mod(0, 4.)
    assert not mol.nucmod
    mf = solve(mol)
    device = mf.to_gpu()
    z = [-.4, .5]
    host, gpu = [md.kernel(state, z, mol.atom_coords(), bond=(0, 1)) for state in (mf, device)]
    np.testing.assert_allclose(host.dipole, gpu.dipole, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(host.derivative.charge, gpu.derivative.charge, atol=1.e-10, rtol=0.)
    point = md.kernel(solve(molecule('HeH')), z, mol.atom_coords(), bond=(0, 1))
    assert np.max(abs(point.dipole-gpu.dipole)) > 1.e-4
