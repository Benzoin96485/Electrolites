"""A100 checks of the transformed Coulomb Hamiltonian and both responses."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import x2c_coulomb as reference
from electrolites import x2c_coulomb as pc


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('finite,cart', [(False, True), (True, False)])
def test_rkb_device(device, finite, cart):
    mol = reference.cluster(finite, cart)
    errors = reference.compare(mol, gpu=True, block_size=1)
    for name in ('norm', 'hcore', 'eri', 'j', 'k', 'energy'):
        assert errors[name] < 2.e-11
    for name in ('electric_error', 'spin_error'):
        assert max(errors[name]) < 5.e-9


@pytest.mark.parametrize('uhf', [False, True])
def test_device_scf_and_operators(device, uhf):
    mol = (reference.cluster() if uhf else
           gto.M(atom='Li 0 0 0; H .3 -.1 1.65', basis='sto-3g', verbose=0))
    opts = dict(light_speed=12., conv_tol=1.e-12, conv_tol_grad=5.e-9)
    a = pc.solve(mol, **opts)
    b = pc.solve(mol, gpu=True, block_size=1, **opts)
    assert b.backend == 'gpu' and b.integrals.blocks > 1
    assert b.residual < 1.e-7
    assert_allclose(a.e_tot, b.e_tot, atol=3.e-11, rtol=0.)
    assert_allclose(a.dipole().total, b.dipole().total, atol=1.e-7, rtol=0.)
    for data in (b.mo_energy, b.mo_occ, b.mo_coeff, b.density, b.integrals.eri,
                 *b.integrals.get_jk(b.density)):
        assert isinstance(data, device.ndarray)
    assert_allclose(b.integrals.eri.get(), a.integrals.eri, atol=3.e-12, rtol=0.)
    assert max(reference.direct(b.integrals, b.density).values()) < 1.e-11
    d = device.asarray(a.density)
    ref, test = a.efg([0])[0], b.integrals.efg(d, [0])[0]
    for key in ('V', 'V_el_one', 'V_el_two', 'rho0', 'rho_two'):
        assert_allclose(ref[key], test[key], atol=5.e-10, rtol=1.e-10)
    if uhf:
        ref, test = a.hfc([0])[0], b.integrals.hfc(d, [0])[0]
        for key in ('A', 'A_one', 'A_two', 'A_iso', 'A_dip', 'A_antisym'):
            assert_allclose(ref[key], test[key], atol=5.e-9, rtol=1.e-10)
        with pytest.raises(ValueError):
            b.integrals.get_jk(device.asarray(np.full_like(a.density, np.nan)))


@pytest.mark.parametrize('mode', ['spin', 'charge'])
def test_finite_field_device(device, mode):
    probe = reference.magnetic_scf if mode == 'spin' else reference.field_scf
    result = probe(reference.cluster(), gpu=True)
    assert result['error'] < 4.e-8
