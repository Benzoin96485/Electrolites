"""Independent CPU and GPU4PySCF calculations with mixed-source NLE."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.nle_source import RADICAL, WATER, build, probe
from electrolites import nle_hessian as nle

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('spin,options', [
    (0, dict(cavity='DROP', point=True, scheme='ORCA7', mix=True)),
    (0, dict(cavity='ISWIG', xc='pbe0')),
    (1, dict(cavity='SWIG', xc='pbe', fit=True, point=True)),
    (0, dict(cavity='ISODENSITY', scheme='MOIST2', xc='tpss', fit=True)),
    (1, dict(cavity='ISODENSITY', point=True)),
])
def test_parity_and_reuse(spin, options):
    mol = gto.M(atom=RADICAL if spin else WATER, spin=spin, basis='sto-3g', verbose=0)
    cpu = build(mol, **options)
    device = build(mol, gpu=True, **options)
    s = device.with_solvent
    assert s.to_cpu().settings() == cpu.with_solvent.settings()
    assert cpu.with_solvent.to_gpu().nle_source == 'mixed'
    assert abs(float(cpu.e_tot)-float(device.e_tot)) < 5.e-8
    ref, other = nle.analyze(cpu), nle.analyze(device)
    assert other['response_residual'] < 1.e-9
    assert other['gradient_check'] < 1.e-8
    assert other['translation'] < 1.e-6
    for key in ('hessian', 'gradient', 'dipole_derivative'):
        assert isinstance(other[key], np.ndarray)
        assert abs(other[key]-ref[key]).max() < 3.e-6
    for key in ('fock', 'fock1', 'hessian', 'density_kernel'):
        assert abs(ref['fixed'][key]-other['fixed'][key]).max() < 5.e-7
    sample = cp.asarray(np.random.default_rng(569).normal(size=(2, 3, mol.nao, mol.nao)))
    action = other['fixed']['response']
    result = action(sample)
    assert isinstance(result, cp.ndarray)
    np.testing.assert_allclose(result.get(), action(sample.get()), atol=1.e-11)
    if options['cavity'] != 'ISODENSITY' and not options.get('mix'):
        ordinary = s._B_dot_x(sample)
        assert isinstance(ordinary, cp.ndarray)
        np.testing.assert_allclose(ordinary.get(), result.get(), atol=1.e-10)
    saved = s.surface
    driver = device.Hessian()
    sub = driver.kernel(atmlst=[2, 0])
    assert isinstance(sub, np.ndarray) and isinstance(driver.dipole_derivative, np.ndarray)
    np.testing.assert_allclose(sub, other['hessian'][np.ix_([2, 0], [2, 0])], atol=1.e-8)
    assert s.surface is saved


def test_displaced_open_shell():
    mol = gto.M(atom=RADICAL, spin=1, basis='sto-3g', verbose=0)
    result = probe(mol, dict(gpu=True, point=True, fit=True, cavity='DROP', xc='pbe'),
                   angular=False)
    assert not result['changes']
    for sample in result['direction']:
        assert sample['energy1'] < 1.e-6
        assert sample['energy2'] < 3.e-6
        assert sample['gradient1'] < 4.e-6
        assert sample['dipole1'] < 8.e-6
