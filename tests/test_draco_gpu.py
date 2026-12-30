"""GPU continuum, radius response, scanner and CPU conversion."""
import os

import numpy as np
import pytest
from pyscf import scf

from benchmarks.draco_compare import molecule, reference, solve, values
from electrolites import draco, draco_data, moist

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


def test_device_spheres():
    """This test needs no external parameter data."""
    mol = molecule(reference()['eeq-smd-water-water'], '6-31g')
    radii = draco.Draco({'H': (.7, .25, -.15), 'O': (.5, .3, .12, .4)}, acidity=.10)
    ref = moist.attach(scf.RHF(mol), cavity='ISWIG', radii=radii, point_potential=True,
                       width_table='jpcb2005', switch_cutoff=1.e-7, lebedev_order=23)
    ref.run(conv_tol=1.e-12)
    dev = ref.to_gpu().run(conv_tol=1.e-12)
    host = dev.to_cpu().run(conv_tol=1.e-12)
    assert ref.converged and dev.converged and host.converged
    g = ref.nuc_grad_method().kernel()
    for mf in (dev, host):
        assert mf.with_solvent.width_table == 'jpcb2005'
        assert mf.with_solvent.switch_cutoff == 1.e-7
        assert abs(mf.e_tot-ref.e_tot) < 1.e-9
        assert np.max(abs(cp.asnumpy(mf.nuc_grad_method().kernel())-g)) < 1.e-7


@pytest.mark.parametrize('key', ['eeq-cpcm-water-amino', 'eeq-smd-dmso-formate',
                                 'ceh-smd-acetonitrile-ammonium'])
def test_molecular_gradient(key):
    if not draco_data.archive_path().is_file() and not os.getenv('ELECTROLITES_DRACO_DATA'):
        pytest.skip('optional DRACO v1.0.0 data')
    if key.startswith('ceh') and not os.getenv('ELECTROLITES_XTB'):
        pytest.skip('optional ELECTROLITES_XTB')
    case = reference(key[:3])[key]
    mol = molecule(case)
    host = solve(mol, case, matched=True)
    dev = solve(mol, case, matched=True, gpu=True)
    a, b = values(host), values(dev)
    assert isinstance(dev.with_solvent.surface['grid_coords'], cp.ndarray)
    assert a['radii'] == b['radii'] and a['points'] == b['points'] == case['points']
    assert abs(a['energy']-b['energy']) < 1.e-9
    assert abs(a['cds']-b['cds']) < 1.e-13
    assert np.max(abs(np.array(a['gradient'])-b['gradient'])) < 2.e-7
    if key == 'eeq-smd-dmso-formate':
        scanner = dev.as_scanner()
        assert scanner.with_solvent is not dev.with_solvent
        moved = mol.set_geom_(mol.atom_coords()*1.01, unit='Bohr', inplace=False)
        fresh = solve(moved, case, matched=True)
        assert abs(float(scanner(moved))-fresh.e_tot) < 2.e-9
        after = dev.to_cpu().run(conv_tol=1.e-12)
        assert abs(after.e_tot-host.e_tot) < 1.e-9
        assert after.with_solvent._terms()['energy'] == pytest.approx(a['cds'], abs=1.e-12)


@pytest.mark.parametrize('program', ['XTB', 'TBLITE'])
def test_open_ceh_device_stencil(program):
    """Both electronic solvers pass the molecular spin and preserve the surface."""
    from benchmarks.draco_hessian import RADICAL
    from electrolites import draco_hessian
    from pyscf import gto

    path = os.getenv('ELECTROLITES_'+program)
    if not path or not draco_data.archive_path().is_file():
        pytest.skip('optional CEH and DRACO data')
    mol = gto.M(atom=RADICAL, spin=1, basis='sto-3g', verbose=0)
    results = []
    for gpu in (False, True):
        mf = scf.UHF(mol).density_fit()
        if gpu:
            mf = mf.to_gpu()
        mf = draco.attach(mf, charges='ceh', step=.002, **{program.lower(): path})
        mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=350)
        assert mf.converged
        original = mf.with_solvent.surface
        response = draco_hessian.analyze(mf, method='gradient', step=.002)
        assert mf.with_solvent.surface is original
        assert isinstance(original['grid_coords'], cp.ndarray if gpu else np.ndarray)
        assert response['minimum_overlap'] > .999
        results.append(response)
    for key in ('gradient', 'hessian', 'dipole_derivative'):
        assert isinstance(results[1][key], np.ndarray)
        assert abs(results[0][key]-results[1][key]).max() < 4.e-6
