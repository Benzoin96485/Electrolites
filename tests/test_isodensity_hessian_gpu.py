"""Isodensity response from independent CPU and device SCF references."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.isodensity_hessian import RADICAL, WATER, _case, _values
from electrolites import isodensity_hessian as iso

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


@pytest.mark.parametrize('radical,options', [
    (False, dict(model='mix', point=True, scheme='ORCA7')),
    (True, dict(model='pv')),
    (False, dict(model='nle')),
    (True, dict(model='dpcm', fit=True, xc='pbe')),
    (False, dict(model='slic', fit=True, xc='tpss')),
    (True, dict(model='cpcm', fit=True, xc='tpss')),
])
def test_equilibrium_response(radical, options):
    mol = gto.M(atom=RADICAL if radical else WATER, spin=int(radical),
                basis='sto-3g', verbose=0)
    cpu = iso.analyze(_case(mol, **options))
    gpu = _case(mol, gpu=True, **options)
    before = iso._surface(gpu)
    dev = iso.analyze(gpu)
    assert dev['response_residual'] < 1.e-9
    assert dev['gradient_check'] < 1.e-8
    assert dev['translation'] < 2.e-6
    assert iso._surface(gpu) is before
    for key in ('gradient', 'hessian', 'dipole_derivative'):
        assert isinstance(dev[key], np.ndarray)
        assert abs(cpu[key]-dev[key]).max() < 3.e-6

    # Apply the same packed matrix to device and host batches, including
    # non-symmetric perturbations. A common total-density potential acts
    # on both spin channels of an unrestricted calculation.
    rng = np.random.default_rng(3512)
    trial = rng.normal(size=(2, 3, mol.nao, mol.nao))
    reaction = dev['fixed']['response']
    v = reaction(cp.asarray(trial))
    assert isinstance(v, cp.ndarray)
    np.testing.assert_allclose(v.get(), reaction(trial), atol=1.e-10, rtol=1.e-10)


@pytest.mark.parametrize('options', [dict(model='mix'), dict(model='cpcm', xc='tpss', fit=True)])
def test_fresh_device_calculations(options):
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    mf = _case(mol, gpu=True, **options)
    driver = mf.Hessian()
    h = driver.kernel()
    mu = driver.dipole_derivative
    assert isinstance(h, np.ndarray) and isinstance(mu, np.ndarray)
    np.testing.assert_allclose(driver.kernel(atmlst=[1]), h[1:2, 1:2], atol=1.e-8)
    np.testing.assert_allclose(driver.dipole_derivative, mu[1:2], atol=1.e-8)
    unit = np.random.default_rng(314).normal(size=(3, 3))
    unit /= np.linalg.norm(unit)
    h1 = np.einsum('abxy,by->ax', h, unit)
    mu1 = np.einsum('axy,ax->y', mu, unit)
    energy = float(mf.energy_tot())
    step = .003

    def probe(j):
        other = mol.set_geom_(mol.atom_coords()+step*j*unit, unit='Bohr', inplace=False)
        data = _values(_case(other, gpu=True, **options))
        data[0] -= energy
        return data

    p, m, pp, mm = (probe(k) for k in (1., -1., 2., -2.))
    first = (8.*(p-m)-pp+mm)/(12.*step)
    curvature = (16.*(p[0]+m[0])-pp[0]-mm[0])/(12.*step**2)
    assert abs(curvature-(unit*h1).sum()) < 2.e-6
    assert abs(first[1:10]-h1.ravel()).max() < 3.e-6
    assert abs(first[10:]-mu1).max() < 5.e-6
