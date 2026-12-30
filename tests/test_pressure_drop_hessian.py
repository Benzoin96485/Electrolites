"""Nuclear pressure Hessians with implicitly projected, branching SvdW-DROP grids."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites.pressure import Pressure
from test_pressure_hessian import TURN, WATER, check_slopes, device, energy_grad, moved, reference


GRID = dict(surface_discretization_method='DROP', lebedev_order=11)
LOAD = dict(**GRID, gostshyp=40., pv=6.)


@pytest.mark.parametrize('scheme', ['DROP', 'ORCA7', 'MOIST2'])
def test_branching_volume(scheme):
    # Several projections of the same anchor, including partly open gates.
    angle = np.arange(6)*np.pi/3
    x = 6.05*np.c_[np.cos(angle), np.sin(angle), .1*np.cos(3*angle)]
    mol = gto.M(atom=[('He', y) for y in x], unit='Bohr', verbose=0)
    opts = dict(**GRID, scheme=scheme, radii_table=np.full(120, 3.))
    model = Pressure(mol, **opts).build()
    state = model.surface._state
    assert max(i.shape[1] for i, dx, dg in state['shares']) > 1
    assert np.any((state['gate'] > 0.) & (state['gate'] < 1.))
    h = model.volume_hessian()
    assert abs(h.sum(axis=0)).max() < 2.e-11
    assert abs(h-h.transpose(1, 0, 3, 2)).max() < 2.e-10
    direction = np.random.default_rng(530).normal(size=x.shape)
    direction /= np.linalg.norm(direction)
    hd = np.einsum('abxy,by->ax', h, direction)
    errors = []
    for step in (.0002, .0001, .00005):
        up, down = (Pressure(moved(mol, sign*step*direction), **opts).build()
                    for sign in (1., -1.))
        delta = up.surface.volume_gradient()-down.surface.volume_gradient()
        errors.append(delta/(2.*step)-hd)
    for coarse, fine in zip(errors, errors[1:]):
        assert abs(fine).max() < .26*abs(coarse).max()
        assert abs((4*fine-coarse)/3).max() < 1.e-6


def test_drop_fixed():
    """Check all nuclear columns of the frozen AO energy and operator."""
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    opts = dict(**LOAD, blend=(5.5, 1., .25, 3.))
    model = Pressure(mol, **opts)
    h, v = model.fixed_derivatives(dm)
    assert abs(h.sum(axis=0)).max() < 1.e-11
    assert abs(v.sum(axis=0)).max() < 1.e-11
    model.max_memory = 25.
    h1, v1 = model.fixed_derivatives(dm)
    np.testing.assert_allclose(h1, h, atol=1.e-11)
    np.testing.assert_allclose(v1, v, atol=1.e-11)
    model.max_memory = .1
    with pytest.raises(MemoryError, match='DROP'):
        model.volume_hessian()

    def slope(delta):
        p = Pressure(moved(mol, delta), **opts)
        return p.grad(dm), p.kernel(dm)[1]

    for atom, axis in np.ndindex(len(h), 3):
        errors = []
        for step in (.0004, .0002):
            d = np.zeros((len(h), 3))
            d[atom, axis] = step
            (gp, vp), (gm, vm) = slope(d), slope(-d)
            errors.append(np.r_[((gp-gm)/(2*step)-h[atom, :, axis]).ravel(),
                                ((vp-vm)/(2*step)-v[atom, axis]).ravel()])
        assert abs(errors[1]).max() < .29*abs(errors[0]).max()+1.e-9
        assert abs((4*errors[1]-errors[0])/3).max() < 2.e-9


def test_drop_relaxed():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)

    def run(m):
        return reference('rhf', m, **LOAD)

    mf = run(mol)
    h = mf.Hessian().kernel()
    assert np.max(abs(h.sum(axis=0))) < 1.e-6
    check_slopes(h, lambda delta: energy_grad(run(moved(mol, delta))), mf.e_tot,
                 grad_tol=2.e-6, energy_tol=6.e-6)
    coords = mol.atom_coords() @ TURN.T+np.array([.9, 2., 3.])
    new = run(mol.set_geom_(coords, unit='Bohr', inplace=False))
    np.testing.assert_allclose(new.Hessian().kernel(), TURN @ h @ TURN.T, atol=3.e-7)


def test_drop_projection_guards():
    atom = gto.M(atom='He 1 2 3', verbose=0)
    assert abs(Pressure(atom, **GRID).volume_hessian()).max() < 1.e-13

    # Facing anchors of these two spheres do not have isolated stationary
    # projections on the symmetry axis. The first-order surface omits them.
    mol = gto.M(atom='He 0 0 0; Ne 5.45 0 0', unit='Bohr', verbose=0)
    table = np.zeros(120)
    table[2], table[10] = 3.5, 3.
    p = Pressure(mol, radii_table=table, **GRID)
    with pytest.raises(ValueError, match='missing stationary'):
        p.volume_hessian()

    # Deliberately spoil a KKT multiplier on an otherwise smooth surface.
    model = Pressure(gto.M(atom=WATER, verbose=0), **GRID).build()
    model.surface._state['branches']['lam'][0] += .01
    with pytest.raises(ValueError, match='unconverged DROP'):
        model.volume_hessian()


def test_drop_gpu():
    cp = device()
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    a, b = (reference('rhf', mol, gpu, **LOAD) for gpu in (False, True))
    assert isinstance(b.mo_coeff, cp.ndarray)
    np.testing.assert_allclose(a.Hessian().kernel(), b.Hessian().kernel(),
                               rtol=0., atol=3.e-6)
