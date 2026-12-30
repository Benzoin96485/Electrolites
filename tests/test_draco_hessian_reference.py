"""Optional fitted models. See test_draco_hessian.py for the public checks."""
import os

import numpy as np
from pyscf import scf
import pytest

from benchmarks.draco_compare import molecule, reference
from benchmarks.draco_hessian import _values
from electrolites import draco, draco_data, draco_hessian


@pytest.fixture
def archive():
    path = draco_data.archive_path()
    if not path.is_file() and not os.getenv('ELECTROLITES_DRACO_DATA'):
        pytest.skip('optional DRACO v1.0.0 data')
    return path


def _build(mol, data, case, **kwargs):
    mf = draco.attach(scf.HF(mol), case['solvent'], case['model'], data=data,
                      eps=case['eps'], **kwargs)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=350)
    assert mf.converged
    return mf


@pytest.mark.parametrize('key', ['eeq-cpcm-water-water', 'eeq-smd-acetonitrile-water',
                                 'eeq-cpcm-water-amino', 'eeq-smd-water-ch3i',
                                 'eeq-cpcm-acetonitrile-ammonium', 'eeq-smd-water-formate'])
def test_archive(archive, key):
    case = reference(iodine=key.endswith('ch3i'))[key]
    mol = molecule(case)
    mf = _build(mol, archive, case)
    result = draco_hessian.analyze(mf, order=4)
    assert result['translation'] < 2.e-6
    assert result['dipole_translation'] < 2.e-7
    assert result['electrostatic_check'] < 1.e-8
    if case['model'] == 'smd':
        with pytest.raises(NotImplementedError):
            mf.Hessian()
        assert abs(result['cds_hessian']).max() > 1.e-6
        assert result['stencil_evaluations'] == 12*mol.natm
    u = np.random.default_rng(314).normal(size=(mol.natm, 3))
    u /= np.linalg.norm(u)
    step = .003
    x = mol.atom_coords()
    p, m, pp, mm = (_values(_build(mol.set_geom_(x+t*step*u, unit='Bohr', inplace=False),
                                   archive, case)) for t in (1., -1., 2., -2.))
    curvature = (16.*(p[0]+m[0])-pp[0]-mm[0]-30.*float(mf.energy_tot()))/(12.*step**2)
    fd = (8.*(p-m)-pp+mm)/(12.*step)
    hv = np.einsum('abxy,by->ax', result['hessian'], u)
    assert abs(curvature-(u*hv).sum()) < 4.e-6
    assert abs(fd[1:-3]-hv.ravel()).max() < 3.e-6
    assert abs(fd[-3:]-np.einsum('axy,ax->y', result['dipole_derivative'], u)).max() < 6.e-6


def test_ceh_nested_step(archive):
    if not os.getenv('ELECTROLITES_XTB'):
        pytest.skip('optional ELECTROLITES_XTB')
    case = reference('ceh')['ceh-cpcm-water-water']
    mol = molecule(case, 'sto-3g')
    mf = _build(mol, archive, case, charges='ceh', step=.002)
    with pytest.raises(NotImplementedError, match='native EEQ'):
        draco_hessian.kernel(mf)
    with pytest.warns(RuntimeWarning, match='surface'):
        results = [draco_hessian.analyze(mf, method='gradient', step=step, strict_surface=False)
                   for step in (.002, .001)]
    assert abs(results[0]['hessian']-results[1]['hessian']).max() < 2.e-5
    assert max(r['asymmetry'] for r in results) < 3.e-5
    assert max(r['translation'] for r in results) < 3.e-5
