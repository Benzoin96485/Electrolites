"""Independent GPU4PySCF references for the fixed-radius solvent response."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.moist_hessian import RADICAL, WATER, build, probe
from electrolites import moist_hessian as hess

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('spin,options', [
    (0, dict(model='iefpcm', scheme='ORCA7')),
    (0, dict(model='ssvpe', cavity='ISWIG', xc='pbe0', fit=True)),
    (0, dict(model='slic', cavity='DROP', point=True)),
    (1, dict(model='dpcm', cavity='SWIG', fit=True, xc='pbe')),
    (1, dict(model='lpb', cavity='ISWIG', point=True)),
    (0, dict(model='nle', cavity='DROP')),
    (0, dict(model='mix', cavity='DROP', point=True)),
])
def test_equilibrium(spin, options):
    mol = gto.M(atom=RADICAL if spin else WATER, spin=spin, basis='sto-3g', verbose=0)
    cpu = build(mol, **options)
    gpu = build(mol, gpu=True, **options)
    assert gpu.with_solvent.to_cpu().settings() == cpu.with_solvent.settings()
    assert abs(float(cpu.e_tot)-float(gpu.e_tot)) < 5.e-8
    ref = hess.analyze(cpu)
    result = hess.analyze(gpu)
    assert result['gradient_check'] < 1.e-8 and result['response_residual'] < 1.e-9
    for key in ('hessian', 'gradient', 'dipole_derivative'):
        assert isinstance(result[key], np.ndarray)
        np.testing.assert_allclose(result[key], ref[key], atol=3.e-6, rtol=0.)
    for key in ('hessian', 'fock', 'fock1'):
        np.testing.assert_allclose(result['fixed'][key], ref['fixed'][key], atol=5.e-7, rtol=0.)
    sample = cp.asarray(np.random.default_rng(33).normal(size=(2, 3, mol.nao, mol.nao)))
    action = result['fixed']['response']
    device = action(sample)
    assert isinstance(device, cp.ndarray)
    np.testing.assert_allclose(device.get(), action(sample.get()), atol=1.e-11)
    np.testing.assert_allclose(device.get(), ref['fixed']['response'](sample.get()), atol=1.e-7)
    if options['model'] != 'mix':
        np.testing.assert_allclose(device.get(), gpu.with_solvent._B_dot_x(sample).get(),
                                   atol=1.e-10)
    block = gpu.Hessian().kernel(atmlst=[2, 0])
    np.testing.assert_allclose(block, result['hessian'][np.ix_([2, 0], [2, 0])], atol=1.e-8)


def test_open_shell_stencil():
    mol = gto.M(atom=RADICAL, spin=1, basis='sto-3g', verbose=0)
    out = probe(mol, dict(model='slic', gpu=True, fit=True, xc='pbe', point=True),
                angular=False, steps=(.001, .0005))
    assert not out['changes']
    for sample in out['direction']:
        assert sample['gradient1'] < 4.e-6
        assert sample['dipole1'] < 8.e-6
