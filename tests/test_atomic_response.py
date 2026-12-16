"""Atomic tensor order, sum rules, origin covariance and independent fields."""
import numpy as np
import pytest
from pyscf import dft, scf

from benchmarks.atomic_properties import converge, molecule
from benchmarks.atomic_response import NAMES, errors
from electrolites import atomic_response, stockholder


@pytest.mark.parametrize('name', NAMES)
def test_orca_electric_tables(name):
    result = atomic_response.analyze(converge(molecule(name)), level=5)
    err = errors(name, result)
    assert result['backend'] == 'cpu' and result['proatoms'] == 'orca7'
    assert result['residual'] < 1e-8
    assert abs(result['quadrature_error']).max() < 1e-6
    assert err['analytic'] < 2e-5, err
    if name == 'lif':
        # The ORCA atomic table is itself affected by its integration error.
        assert err['dipole'] < 1e-3 and err['quadrupole'] < 8e-3, err
        assert err['polarizability'] < 8e-3, err
    else:
        assert max(err.values()) < 2e-5, err
    raw = result['polarizability']
    np.testing.assert_allclose(raw.sum(axis=0), result['analytic'], atol=1e-6, rtol=0)
    np.testing.assert_allclose(result['symmetric_polarizability'], .5*(raw+raw.transpose(0, 2, 1)))
    np.testing.assert_allclose(result['isotropic'], raw.trace(axis1=1, axis2=2)/3)
    if name == 'so2':
        assert abs(raw[1, 1, 2]-raw[1, 2, 1]) > 2.


def test_shifted_origin_and_centered_moments():
    mf = converge(molecule('nh2'))
    center = stockholder.hirshfeld(mf, level=2)
    a = atomic_response.analyze(mf, level=2)
    shift = np.array([.8, -.11, -.54])
    b = atomic_response.analyze(mf, origin=shift, level=2, block_size=1509)
    pos = mf.mol.atom_coords()
    mom = center['dipole']
    q = center['charges']
    np.testing.assert_allclose(mom+pos*q[:, None], a['dipole'], atol=1e-11, rtol=0)
    cross = pos[:, :, None] * mom[:, None, :]
    expected = center['quadrupole'] + cross + cross.transpose(0, 2, 1)
    expected += q[:, None, None] * pos[:, :, None] * pos[:, None, :]
    np.testing.assert_allclose(expected, a['quadrupole'], atol=1e-11, rtol=0)
    np.testing.assert_allclose(b['dipole'], a['dipole']-shift*q[:, None], atol=1e-11, rtol=0)
    delta = shift[:, None] * a['charge_response'][:, None, :]
    np.testing.assert_allclose(b['polarizability'], a['polarizability']-delta, atol=1e-8, rtol=0)
    np.testing.assert_allclose(b['analytic'], a['analytic'], atol=1e-8, rtol=0)


@pytest.mark.parametrize('name', ['water', 'nh2'])
def test_cartesian_finite_fields(name):
    # Independently reoptimize the wave function in all six signed fields.
    mol = molecule(name)
    mf = converge(mol)
    step = 1e-4
    response = atomic_response.analyze(mf, level=2)
    ints = mol.intor_symmetric('int1e_r', comp=3)
    for j in range(3):
        signed = []
        for sign in (1, -1):
            calc = (scf.UHF if mol.spin else scf.RHF)(mol)
            core = mf.get_hcore() + sign*step*ints[j]
            calc.get_hcore = lambda *args, h=core: h
            # At this scale the energy change is below roundoff. Use a
            # tight gradient criterion for the independent field solves.
            calc.set(conv_tol=1e-14, conv_tol_grad=1e-10, max_cycle=300, direct_scf=False)
            calc.check_convergence = lambda env: env['norm_gorb'] < 5e-11
            calc.kernel(dm0=mf.make_rdm1())
            assert calc.converged
            x = atomic_response.analyze(calc, level=2, polar=False)
            assert 'polarizability' not in x
            signed.append(x)
        for key, deriv in [('dipole', 'polarizability'), ('charges', 'charge_response')]:
            fd = (signed[0][key]-signed[1][key])/(2*step)
            np.testing.assert_allclose(fd, response[deriv][..., j], atol=2e-5, rtol=0)


@pytest.mark.parametrize('name', ['water', 'nh2'])
def test_pbe_response(name):
    mol = molecule(name)
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='pbe')
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    out = atomic_response.analyze(mf, level=3)
    np.testing.assert_allclose(out['analytic'], out['analytic'].T, atol=1e-8, rtol=0)
    assert abs(out['quadrature_error']).max() < 2e-4


def test_refused_inputs():
    mf = converge(molecule('water'))
    for kwargs in [dict(origin=[0.]), dict(origin=[0., 0., np.inf]), dict(tol=-.1),
                   dict(max_cycle=0), dict(block_size=False)]:
        with pytest.raises(ValueError):
            atomic_response.analyze(mf, **kwargs)
    with pytest.raises(ValueError, match='converge'):
        atomic_response.analyze(scf.RHF(mf.mol))
    ro = scf.ROHF(molecule('nh2')).run()
    with pytest.raises(NotImplementedError, match='integer'):
        atomic_response.analyze(ro)
