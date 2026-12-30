"""Coulomb picture change in a fixed spin-free one-electron subspace."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import ao2mo, gto, lib, scf

from benchmarks import x2c_coulomb as reference
from electrolites import efg_hfc, scalar_rel, x2c_coulomb as pc
from electrolites._x2c_eri import adjoint

C = lib.param.LIGHT_SPEED


@pytest.mark.parametrize('finite,uncontract,c', [
    (True, False, C), (True, True, 15.), (False, False, 15.), (False, True, C)])
def test_rkb_subspace_and_fd(finite, uncontract, c):
    errors = reference.compare(reference.cluster(finite), c, uncontract=uncontract)
    for name in ('norm', 'hcore', 'eri', 'j', 'k', 'energy'):
        assert errors[name] < 2.e-11
    for name in ('electric_error', 'spin_error'):
        assert max(errors[name]) < 5.e-9
    # An omitted response must be resolvable above independent FD noise.
    # The electric term is O(c^-4), so amplify it with the reduced-c case.
    for name in (('spin', 'electric') if c < 20 else ('spin',)):
        assert abs(errors[name][1]) > 100*max(1.e-11, sum(errors[name+'_error']))


@pytest.mark.parametrize('cart', [False, True])
def test_packed_slab_jk_and_density_batches(cart):
    mol = gto.M(atom='He .1 .2 .4; He -.4 -.6 .8',
                basis=[[0, [4., .4], [.8, .6]], [1, [.91, 1.]], [2, [.57, 1.]]],
                cart=cart, verbose=0)
    full = pc.build(mol)
    tiles = pc.build(mol, block_size=1)
    assert tiles.blocks > 1 and full.blocks == 1
    assert_allclose(tiles.eri, full.eri, atol=2.e-12, rtol=0.)
    assert_allclose(full.hcore, scalar_rel.ScalarHelper(mol, 'x2c').get_hcore(), atol=1.e-13)
    dm = np.random.default_rng(24).normal(size=(3, 2, mol.nao, mol.nao))
    dm += dm.swapaxes(-1, -2)
    g = ao2mo.restore(1, full.eri, mol.nao)
    j, k = tiles.get_jk(dm)
    assert_allclose(j, np.einsum('ijkl,...kl->...ij', g, dm), atol=4.e-12, rtol=1.e-12)
    assert_allclose(k, np.einsum('ijkl,...jk->...il', g, dm), atol=4.e-12, rtol=1.e-12)


@pytest.mark.parametrize('spin', [False, True])
def test_adjoint_with_unrelated_spin_densities(spin):
    mol = reference.cluster()
    h = pc.build(mol, light_speed=13.)
    rng = np.random.default_rng(93)
    d = rng.normal(size=(2, mol.nao, mol.nao))
    d += d.transpose(0, 2, 1)
    r = [rng.normal(size=h.large.shape) for _ in range(2)]
    q = adjoint(h.large, h.small, h._half, d, spin)
    analytic = sum(np.sum(a*b) for a, b in zip(q, r))
    # Vary arbitrary entries of L and S against the full 4c energy.
    ref = reference.RKB(mol, 13.)
    base = np.vstack([h.large, 26*h.small])
    direction = np.vstack([r[0], 26*r[1]])

    def energy(t):
        p = np.array([base+t*direction, base+(-t if spin else t)*direction])
        dm = p @ d @ p.transpose(0, 2, 1)
        total = dm.sum(axis=0)
        j = np.einsum('ijkl,ij,kl', ref.g4, total, total, optimize=True)
        k = np.einsum('ijkl,xjk,xil', ref.g4, dm, dm, optimize=True)
        return .5*(j-k)

    def fd(step):
        return (energy(step)-energy(-step))/(2*step)
    assert_allclose((4*fd(1.e-4)-fd(2.e-4))/3, analytic, atol=2.e-8, rtol=1.e-8)


def test_nr_limit_and_interaction_order():
    mol = reference.cluster()
    nr = mol.intor('int2e', aosym='s4')
    delta = [np.max(abs(pc.build(mol, light_speed=c).eri-nr)) for c in (C, 2*C, 4*C, 1.e5)]
    assert_allclose(np.array(delta[:2])/delta[1:3], 4., atol=2.e-3, rtol=0.)
    assert delta[-1] < 1.e-10


def test_orbital_and_coulomb_contributions():
    mol = reference.cluster()
    result = pc.solve(mol, conv_tol_grad=2.e-9)
    assert result.residual < 1.e-7
    assert_allclose(result.e_tot, result.e_one+result.e_two+mol.energy_nuc(), atol=1.e-13)
    helper = scalar_rel.scalar_relativistic(scf.UHF(mol), 'x2c')
    old = efg_hfc.hfc(helper, [0], dm=result.density, picture_change=2, g_factors={0: 2.})[0]
    new = result.hfc([0], g_factors={0: 2.})[0]
    assert_allclose(new['A_one'], old['A'], atol=1.e-10, rtol=0.)
    assert_allclose(new['A'], new['A_one']+new['A_two'], atol=1.e-12, rtol=0.)
    assert np.max(abs(new['A_two'])) > 1.e-6
    a = efg_hfc.efg(helper, atoms=[0], dm=result.density)[0]
    b = result.efg([0])[0]
    assert_allclose(b['V_el_one'], a['V_el'], atol=1.e-11, rtol=0.)
    assert_allclose(b['V_el_one']+b['V_el_two']+a['V_nuc'], b['V'], atol=1.e-11)
    assert_allclose(b['rho_one'], a['rho0'], atol=1.e-11)
    assert_allclose(b['rho_one']+b['rho_two'], b['rho0'], atol=1.e-11)
    assert_allclose(np.trace(b['V']), 0., atol=1.e-12)


@pytest.mark.parametrize('charge', [0, 1])
def test_electric_field_and_origin(charge):
    mol = (reference.cluster() if charge else
           gto.M(atom='Li 0 0 0; H .3 -.1 1.65', basis='sto-3g', verbose=0))
    check = reference.field_scf(mol)
    assert check['error'] < 2.e-8 and check['residual'] < 1.e-7
    model = pc.solve(mol, field=(0., 0., 3.e-4))
    delta = reference.DIRECTION
    x, y = model.dipole(), model.dipole(delta)
    assert_allclose(x.two, y.two, atol=1.e-11, rtol=0.)
    assert_allclose(y.total-x.total, -charge*delta, atol=1.e-11, rtol=0.)


def test_finite_nuclear_contact():
    mol = reference.cluster()
    r2 = .01875
    mol.set_nuc_mod(0, 1.5/r2)
    opts = dict(light_speed=12., conv_tol=1.e-12, conv_tol_grad=2.e-9)
    x = pc.solve(mol, **opts)
    site = x.efg([0])[0]

    def energy(h):
        other = mol.copy()
        other.set_nuc_mod(0, 1.5/(r2+h))
        return pc.solve(other, dm0=x.density, **opts).e_tot

    def finite(h):
        slope = (energy(h)-energy(-h))/(2*h)
        return slope/(2*np.pi*mol.atom_charge(0)/3)
    fd = (4*finite(1.e-4)-finite(2.e-4))/3
    assert_allclose(fd, site['rho0'], rtol=0., atol=1.e-8)
    assert abs(fd-site['rho_one']) > 4.e-5


def test_single_electron_cancels_exchange():
    mol = gto.M(atom='H .1 -.2 .3', basis='6-31g', spin=1, verbose=0)
    x = pc.solve(mol)
    assert x.unrestricted and abs(x.e_two) < 1.e-12
    assert_allclose(x.hfc()[0]['A_two'], 0., atol=1.e-11)
    assert_allclose(x.dipole().two, 0., atol=1.e-12)


def test_restricted_and_equal_spin_references():
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    a = pc.solve(mol, conv_tol_grad=1.e-8)
    b = pc.solve(a.integrals, unrestricted=True,
                 dm0=np.stack([a.density*.5]*2), conv_tol_grad=1.e-8)
    assert_allclose(a.e_tot, b.e_tot, atol=1.e-11, rtol=0.)
    assert_allclose(a.dipole().total, b.dipole().total, atol=1.e-7, rtol=0.)
    with pytest.raises(ValueError, match='spin'):
        a.hfc()


def test_invalid_inputs_and_memory():
    mol = reference.cluster()
    with pytest.raises(MemoryError):
        pc.build(mol, max_memory=.001)
    for kw in (dict(light_speed=False), dict(light_speed=np.nan), dict(field=[0., 1.]),
               dict(origin=[0., np.inf, 0.]), dict(block_size=False), dict(max_memory=-1.)):
        with pytest.raises(ValueError):
            pc.build(mol, **kw)
    with pytest.raises(TypeError):
        pc.build(mol, gpu='no')
    with mol.with_range_coulomb(.3), pytest.raises(NotImplementedError):
        pc.build(mol)
    h = pc.build(mol)
    with pytest.raises(ValueError, match='unrestricted'):
        pc.solve(h, unrestricted=False)
    with pytest.raises(ValueError, match='cannot change'):
        pc.solve(h, light_speed=C)
    with pytest.raises(RuntimeError, match='converge'):
        pc.solve(h, max_cycle=1)
    d = np.eye(mol.nao)
    with pytest.raises(ValueError, match='shape'):
        pc.solve(h, dm0=d)
    with pytest.raises(ValueError, match='spin densities'):
        h.hfc(np.stack([d, d]))
    for bad in (d[:-1], d+np.tri(mol.nao), np.full_like(d, np.nan)):
        with pytest.raises(ValueError):
            h.get_jk(bad)
    with pytest.raises(NotImplementedError):
        h.get_jk(d.astype(complex))
    with pytest.raises(ValueError, match='operators'):
        h.electric(d, d, d)
    for bad in (-1, True, 2.3, 4):
        with pytest.raises(ValueError, match='index'):
            h.efg(d, [bad])


def test_cached_molecule_changes():
    mol = reference.cluster()
    x = pc.build(mol)
    mol.spin = 3
    assert x.mol.spin == 1
    with pytest.raises(ValueError):
        x.field[0] = .1
    x.mol.charge = -1
    with pytest.raises(ValueError, match='rebuild'):
        pc.solve(x)
    x.mol.charge = 1
    x.xmol.set_nuc_mod(0, 10.)
    with pytest.raises(ValueError, match='rebuild'):
        x.get_jk(np.eye(mol.nao))


@pytest.mark.parametrize('finite', [False, True])
def test_reoptimized_spin_field(finite):
    mol = reference.cluster(finite)
    row = reference.magnetic_scf(mol)
    assert row['e0'] < 1.e-12
    assert abs(row['two']) > 1.e-5 and row['error'] < 1.e-8
    sol = pc.solve(mol, light_speed=12.)
    assert max(reference.direct(sol.integrals, sol.density).values()) < 1.e-11
