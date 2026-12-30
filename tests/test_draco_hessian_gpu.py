"""GPU4PySCF energy, gradient, CPHF/CPKS and DRACO response without fitted data."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.draco_hessian import RADICAL, WATER, _case, _values
from electrolites import draco_hessian

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('radical,options', [
    (False, {}),
    (True, dict(gaussian=True, model='cosmo')),
    (False, dict(xc='pbe0')),
    (True, dict(xc='pbe')),
    (False, dict(fit=True, gaussian=True)),
    (False, dict(xc='tpss', fit=True)),
    (True, dict(xc='tpss', fit=True)),
])
def test_device_response(radical, options):
    mol = gto.M(atom=RADICAL if radical else WATER, basis='sto-3g',
                spin=int(radical), verbose=0)
    host = draco_hessian.analyze(_case(mol, **options))
    mf = _case(mol, gpu=True, **options)
    previous = mf.with_solvent.surface
    dev = draco_hessian.analyze(mf)
    assert isinstance(previous['grid_coords'], cp.ndarray)
    assert previous is mf.with_solvent.surface
    assert dev['response_residual'] < 1.e-9
    assert dev['electrostatic_check'] < 1.e-9
    for key in ('gradient', 'hessian', 'dipole_derivative'):
        assert abs(dev[key]-host[key]).max() < 3.e-6
    unit = np.random.default_rng(422).normal(size=(mol.natm, 3))
    unit /= np.linalg.norm(unit)

    def at(displacement):
        other = mol.set_geom_(mol.atom_coords()+displacement*unit, unit='Bohr', inplace=False)
        return _values(_case(other, gpu=True, **options))

    step = .003
    p, m, pp, mm = (at(t*step) for t in (1., -1., 2., -2.))
    fd = (8.*(p-m)-pp+mm)/(12.*step)
    curvature = (16.*(p[0]+m[0])-pp[0]-mm[0]-30.*float(mf.energy_tot()))/(12.*step**2)
    hv = np.einsum('abxy,by->ax', dev['hessian'], unit)
    assert abs(curvature-(hv*unit).sum()) < 2.e-6
    assert abs(fd[1:10]-hv.ravel()).max() < 3.e-6
    assert abs(fd[-3:]-np.einsum('axy,ax->y', dev['dipole_derivative'], unit)).max() < 5.e-6


def test_device_complete_stencil():
    mol = gto.M(atom='F 0 0 0; H 0 0 .94', basis='sto-3g', verbose=0)
    mf = _case(mol, gpu=True, fit=True)
    result = draco_hessian.vibrational(mf)
    finite = draco_hessian.vibrational(mf, method='gradient', step=.002, order=4)
    assert abs(result['hessian']-finite['hessian']).max() < 3.e-6
    assert abs(result['dipole_derivative']-finite['dipole_derivative']).max() < 5.e-6
    assert result['modes']['frequency'].shape == (1,)
    assert finite['minimum_overlap'] > .999


def test_device_scf_driver():
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    mf = _case(mol, gpu=True, fit=True)
    s = mf.with_solvent
    old = s._host, s._matrix, s._fields, s.surface
    driver = mf.Hessian()
    h = driver.kernel()
    assert isinstance(h, np.ndarray) and isinstance(driver.dipole_derivative, np.ndarray)
    subset = driver.kernel(atmlst=[1])
    assert abs(h[1, 1]-subset[0, 0]).max() < 2.e-9
    assert all(x is y for x, y in zip(old, (s._host, s._matrix, s._fields, s.surface)))
    assert cp.isfinite(mf.get_fock()).all()
