"""EEQ electric derivatives with synthetic, openly specified radius parameters."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.draco_hessian import RADICAL, WATER, _case
from electrolites import moist, moist_electric as electric


def molecule(radical=False):
    return gto.M(atom=RADICAL if radical else WATER, basis='sto-3g', spin=int(radical), verbose=0)


@pytest.mark.parametrize('radical,opts', [
    (False, {}), (True, dict(model='cosmo', gaussian=True)),
    (False, dict(xc='pbe0', fit=True, gaussian=True)),
    (True, dict(xc='pbe', fit=True)), (False, dict(xc='tpss', fit=True)),
    (True, dict(xc='b3lyp', gaussian=True)),
])
def test_cartesian(radical, opts):
    mol = molecule(radical)
    u = np.random.default_rng(22).normal(size=(mol.natm, 3))
    u /= np.linalg.norm(u)

    def ref(t):
        m = mol.set_geom_(mol.atom_coords()+t*u, unit='Bohr', inplace=False)
        return _case(m, order=11, tolerance=1.e-10, **opts)

    mf = ref(0.)
    field = electric.analyze(mf)
    ram = electric.raman_response(mf)
    assert ram['minimum_margin'] > 1.e-8 and ram['translation'] < 1.e-8
    assert ram['stencil_evaluations'] == 0
    np.testing.assert_allclose(ram['polarizability'], field['polarizability'], atol=1.e-10)
    np.testing.assert_allclose(ram['hyperpolarizability'], field['hyperpolarizability'],
                               atol=1.e-7, rtol=0.)
    route = np.einsum('rij,rax->axij', ram['radius_derivative'], ram['radius_jacobian'])
    np.testing.assert_allclose(route, ram['radius_response'], atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(route+ram['fixed_radii'], ram['derivative'], atol=1.e-12)
    assert abs(route).max() > .0001
    h = .0003
    a, b = (electric.polarizability(ref(t)) for t in (h, -h))
    np.testing.assert_allclose((a-b)/(2*h), np.einsum('axij,ax->ij', ram['derivative'], u),
                               atol=2.e-6, rtol=0.)


@pytest.mark.parametrize('gaussian', [True, False])
def test_independent_radius_variations(gaussian):
    """Hold geometry or radii fixed, also when two H atoms have distinct radii."""
    from electrolites._polar_response import static_response

    mol = molecule()
    mf = _case(mol, order=11, gaussian=gaussian)
    result = electric.raman_response(mf)
    radii = mf.with_solvent.radii(mol)[0]

    def value(x, r):
        m = mol.set_geom_(x, unit='Bohr', inplace=False)
        settings = mf.with_solvent.settings()
        settings['radii'] = lambda _: (r, None)
        obj = moist.attach(scf.RHF(m), **settings)
        obj.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
        assert obj.converged
        mu = m.intor_symmetric('int1e_r', comp=3)
        field = static_response(obj, mu, np, 1.e-10, 80)
        return -np.einsum('xij,yij->xy', mu, sum(field['dms']))

    h, xyz = .0003, mol.atom_coords()
    for delta, expected in zip(np.eye(mol.natm), result['radius_derivative']):
        p, m = (value(xyz, radii+t*delta) for t in (h, -h))
        np.testing.assert_allclose((p-m)/(2*h), expected, atol=2.e-6, rtol=0.)
    dx = np.random.default_rng(101).normal(size=xyz.shape)
    dx /= np.linalg.norm(dx)
    p, m = (value(xyz+t*dx, radii) for t in (h, -h))
    frozen = np.einsum('axij,ax->ij', result['fixed_radii'], dx)
    np.testing.assert_allclose((p-m)/(2*h), frozen, atol=2.e-6, rtol=0.)


def test_modes_and_guards():
    mf = _case(molecule(), order=11)
    modes = electric.raman(mf, laser_nm=532.)
    assert modes['activity'].shape == (3,) and np.all(modes['activity'] > 0.)
    assert modes['cds_stencil_evaluations'] == 0
    mf.with_solvent.equilibrium_solvation = False
    with pytest.raises(NotImplementedError, match='equilibrium'):
        electric.polarizability(mf)
    drop = _case(molecule(), order=11, drop=True)
    with pytest.raises(NotImplementedError, match='iSwiG'):
        electric.raman_response(drop)


def test_cds_projection():
    """A geometry-only CDS term changes the modes, leaving d alpha/dX invariant."""
    from benchmarks.draco_hessian import EXAMPLE
    from electrolites import draco

    mol = molecule()
    vacuum_cds = _case(mol, order=11)
    reference = electric.raman(vacuum_cds)
    mf = moist.attach(scf.RHF(mol), radii=draco.Draco(EXAMPLE, acidity=.10),
                      cavity='ISWIG', lebedev_order=11, point_potential=True,
                      nonelectrostatic=draco._CDS('water'))
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    assert mf.converged
    modes = electric.raman(mf)
    assert modes['cds_stencil_evaluations'] == 12*mol.natm
    assert modes['stencil_evaluations'] == 0
    assert abs(modes['frequency']-reference['frequency']).max() > .01
    np.testing.assert_allclose(modes['derivative'], reference['derivative'], atol=1.e-7, rtol=0.)
