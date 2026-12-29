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
        for key, deriv in [('dipole', 'polarizability'), ('charges', 'charge_response'),
                           ('quadrupole', 'quadrupole_response')]:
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


@pytest.mark.parametrize('name,z', [('water', .08), ('nh2', .08j), ('nh2', .08), ('so2', -.08),
                                    ('lif', -.08j)])
def test_dynamic_atomic(name, z):
    import json
    from benchmarks import atomic_dynamic
    from electrolites import multipole

    cases = json.loads(atomic_dynamic.DATA.read_text())
    key = name+('-i' if z.imag else '-r')
    mf = converge(molecule(name))
    ref = cases[key]
    a = atomic_response.analyze(mf, level=5, freq=z)
    assert a['frequency'] == z and a['residual'] < 1.e-8
    np.testing.assert_allclose(a['analytic'], ref['analytic'], atol=2.1e-5, rtol=0)
    np.testing.assert_allclose(a['orca_components'], ref['polarizability'],
                               atol=.01 if name == 'lif' else 3.e-5, rtol=0)
    total = multipole.polarizability(mf, z)
    idx = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
    np.testing.assert_allclose(a['charge_response'].sum(axis=0), 0, atol=2.e-6)
    np.testing.assert_allclose(a['polarizability'].sum(axis=0),
                               total['dipole_dipole'], atol=2.e-6, rtol=0)
    np.testing.assert_allclose(a['analytic_quadrupole_response'][idx],
                               total['quadrupole_dipole'], atol=2.e-8, rtol=0)
    np.testing.assert_allclose(a['quadrupole_response'].sum(axis=0)[idx],
                               total['quadrupole_dipole'], atol=1.e-5, rtol=0)


@pytest.mark.parametrize('z', [0., .03, .15j])
def test_response_origin_law(z):
    mf = converge(molecule('nh2'))
    a = atomic_response.analyze(mf, freq=z, level=2)
    d = np.array([.3, -.15, .62])
    b = atomic_response.analyze(mf, freq=z, level=2, origin=d, block_size=1623)
    np.testing.assert_allclose(a['charge_response'], b['charge_response'], atol=1.e-8)
    ax = np.einsum('aij,k->aikj', a['polarizability'], d)
    ddq = np.einsum('i,j,ak->aijk', d, d, a['charge_response'])
    q = a['quadrupole_response']-ax-ax.swapaxes(1, 2)+ddq
    np.testing.assert_allclose(b['quadrupole_response'], q, atol=1.e-8, rtol=0)
    np.testing.assert_allclose(b['quadrupole_response'], b['quadrupole_response'].swapaxes(1, 2),
                               atol=1.e-11, rtol=0)


def test_frequency_guard():
    mf = converge(molecule('water'))
    for kw in [dict(freq=True), dict(freq=np.inf), dict(freq=.1j+.2), dict(freq=.1, polar=False)]:
        with pytest.raises(ValueError):
            atomic_response.analyze(mf, **kw)


@pytest.mark.parametrize('driver', [scf.RHF, scf.UHF])
def test_one_electron_atom(driver):
    from pyscf import gto
    from electrolites import multipole

    mf = driver(gto.M(atom='H .2 .3 -.1', spin=1, basis='aug-cc-pvtz', verbose=0)).run()
    for z in (0., .09j):
        r = atomic_response.analyze(mf, level=3, freq=z)
        total = multipole.polarizability(mf, z, velocity=False)
        np.testing.assert_allclose(r['polarizability'][0], total['dipole_dipole'],
                                   atol=1.e-6, rtol=0)
        assert abs(r['quadrupole_error']).max() < 2.e-6


@pytest.mark.parametrize('axis', ['r', 'i'])
def test_lif_orca_grid_diagnostic(axis):
    import json
    from benchmarks import atomic_dynamic as ref

    normal = json.loads(ref.DATA.read_text())['lif-'+axis]
    sweep = json.loads(ref.SCAN.read_text())
    inputs = dict(ref.inputs(lif_scan=True))
    keys = ['lif-'+axis+'-'+g for g in ref.ACCURACIES]
    for key in keys:
        assert sweep[key]['input'] == inputs[key]
        np.testing.assert_allclose(sweep[key]['analytic'], normal['analytic'],
                                   rtol=0., atol=2.e-8)
    losses = np.array([ref.grid_errors(sweep[k]) for k in keys])
    assert np.all(losses > 0) and np.all(np.diff(losses, axis=0) < 0)
    assert np.all(np.diff([sweep[k]['points'] for k in keys]) > 0)
    assert np.all(30*losses[-1] < losses[0])
    assert ref.grid_errors(normal)[1] > .0069
