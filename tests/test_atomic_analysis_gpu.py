"""Matched densities and public GPU entry points for J01."""
import numpy as np
import pytest
from pyscf import gto, mcscf, scf

import electrolites

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.fixture(scope='module', autouse=True)
def features():
    electrolites.enable('population', 'stockholder', 'local_spin')


def compare(a, b, keys, tol):
    for key in keys:
        np.testing.assert_allclose(a[key], b[key], atol=tol, rtol=0, err_msg=key)


@pytest.mark.parametrize('reference', ['RHF', 'ROHF', 'UHF', 'UKS'])
def test_molecular_grid(reference):
    from gpu4pyscf import dft, scf as gpu_scf
    from electrolites import population, stockholder, local_spin
    is_rhf = reference == 'RHF'
    atom = 'O 0 0 0;H 0 0 .97' + (';H 0 .92 -.31' if is_rhf else '')
    mol = gto.M(atom=atom, basis='def2-svp', spin=0 if is_rhf else 1, verbose=0)
    if reference == 'UKS':
        mf = dft.UKS(mol, xc='pbe')
        mf.grids.level = 1
    else:
        mf = getattr(gpu_scf, reference)(mol)
    mf.kernel()
    assert mf.converged
    dm = mf.make_rdm1()
    assert isinstance(dm, cp.ndarray)
    cpu = stockholder.analyze(mf, cp.asnumpy(dm), level=1)
    result = population.analyze(mf, methods=('mbis', 'mulliken', 'hirshfeld'),
                                stockholder_options=dict(level=1, block_size=4096), verbose=0)
    for key in cpu:
        assert result[key]['backend'] == 'gpu'
        compare(cpu[key], result[key], ('population', 'charges', 'spin', 'dipole',
                                        'quadrupole', 'octupole', 'radial3'), 2e-9)
    compare(cpu['mbis'], result['mbis'], ('shell_population', 'shell_width'), 2e-9)
    x = local_spin.local_spin(mf)
    y = local_spin.local_spin(mf, dm=cp.asnumpy(dm))
    assert x['backend'] == 'gpu'
    compare(x, y, ('correlation', 'sz', 'population'), 2e-10)


def test_uno_compositions():
    from electrolites import population
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='def2-svp', spin=1, verbose=0)
    mf = scf.UHF(mol).to_gpu().run()
    data = population.uno_populations(mf)
    assert isinstance(data['mo'], cp.ndarray)
    gross = population.analyze(mf, methods=('mulliken', 'lowdin'), verbose=0)
    for key in ('mulliken', 'lowdin'):
        x = data[key]
        np.testing.assert_allclose(x['composition'].sum(axis=0), 1., atol=1e-11, rtol=0)
        np.testing.assert_allclose(x['population'].sum(axis=0), data['occ'], atol=1e-11, rtol=0)
        np.testing.assert_allclose(x['population'].sum(axis=1),
                                   mol.atom_charges()-gross[key]['charges'], atol=1e-11, rtol=0)


@pytest.mark.parametrize('include_core', [False, True])
def test_gpu_cas_spin(include_core):
    from electrolites import local_spin, fci_gpu
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, 2, 2).run()
    ref = local_spin.from_cas(mc, include_core=include_core)
    mc.fcisolver = fci_gpu.FCISolver(mol)
    x = local_spin.from_cas(mc, include_core=include_core, backend='gpu')
    assert x['backend'] == 'gpu'
    compare(x, ref, ('s2', 'correlation', 'population', 'sz'), 1e-10)
