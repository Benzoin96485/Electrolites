"""Device transport, component derivatives and independent displacements."""
import numpy as np
import pytest

from benchmarks import displacement_motion as bench
from benchmarks.spinor_hessian import molecule
from electrolites import displacement_motion as motion
from electrolites import x2c_spinor as sp

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('label,model', [
    ('H2+', 'HF'), ('water', 'HF'), ('water', 'RI'), ('water', 'PCM'), ('NH2', 'PBE0'),
    ('H2+', 'RKB'), ('HeH', 'RKB'), ('cart', 'RKB'), ('water', 'RKB'),
])
def test_fd(label, model):
    row = bench.check(label, model, gpu=True)
    assert row['electrons'] < 2.e-10
    assert max(row[k] for k in ('charge', 'density', 'moment', 'dipole')) < 3.e-6
    if model == 'RKB':
        assert row['defect'] < 1.e-10
        assert max(row[k] for k in ('large', 'small', 'population')) < 5.e-8


@pytest.mark.parametrize('model', ['HF', 'RI', 'RKB'])
def test_bond_motions(model):
    m = molecule('HeH')
    z = np.linspace(-.5, 1.5, 17)
    v = np.random.default_rng(17).normal(size=(5, m.natm, 3))

    def run(gpu):
        opts = dict(bond=(0, 1), fractional=True)
        directions = cp.asarray(v) if gpu else v
        if model == 'RKB':
            s = sp.solve(m, light_speed=12., gpu=gpu, conv_tol_grad=1.e-11)
            result = motion.spinor(s, z, directions, **opts)
            return result.total, result.small
        mf = bench._scalar(m, model, gpu)
        return (motion.kernel(mf, z, directions, **opts),)

    for cpu, gpu in zip(run(False), run(True), strict=True):
        if cpu.dipole is not None:
            np.testing.assert_allclose(cpu.dipole, gpu.dipole, atol=2.e-8, rtol=0.)
        for key in ('charge', 'density', 'first_moment', 'electrons'):
            a, b = (getattr(row.derivative, key) for row in (cpu, gpu))
            np.testing.assert_allclose(a, b, atol=2.e-8, rtol=0.)


def test_input_on_device():
    mol = molecule('water')
    n = mol.nao
    rng = np.random.default_rng(125)
    v = rng.normal(size=(mol.natm, 3))
    a = rng.normal(size=(2, n, n))
    d, dd = a+a.transpose(0, 2, 1)
    z = np.linspace(-4., 4., 263)
    r = [motion.project(mol, xp.asarray(d), xp.asarray(z), xp.asarray(v),
                        dm1=xp.asarray(dd), bond=(0, 2), fractional=True)
         for xp in (np, cp)]
    for key in ('charge', 'density', 'first_moment', 'electrons'):
        a, b = [getattr(x.derivative, key) for x in r]
        np.testing.assert_allclose(a, b, atol=1.e-10, rtol=0.)
