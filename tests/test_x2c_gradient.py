"""Nuclear response of the projected spin-free X2C interaction."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks import x2c_coulomb as ref
from benchmarks import x2c_gradient as grad
from electrolites import scalar_rel, x2c_coulomb as pc


@pytest.mark.parametrize('label,contracted,field', [
    ('cluster', False, False), ('cluster', True, True),
    ('lih', False, True), ('water', True, True)])
def test_relaxed_and_fixed_density(label, contracted, field):
    row = grad.check(label, contracted=contracted, field=field, directional=True)
    assert max(row['error']) < 2.e-8
    assert max(row['translation'], row['torque']) < 1.e-8
    assert row['projection'] > 1.e-7


def test_independent_rkb_split():
    row = grad.split(ref.cluster())
    assert row['projection_error'] < 4.e-9
    assert row['explicit_error'] < 2.e-10
    assert row['projection'] > 1.e-3 and row['interaction'] > .1


def test_atom_order_budget_and_guards():
    mol = ref.cluster()
    full = pc.solve(mol, conv_tol_grad=2.e-9)
    answer = full.gradient(components=True)
    assert isinstance(answer, pc.Gradient)
    assert answer.atoms == (0, 1, 2)
    assert_allclose(answer.total, answer.one+answer.interaction+answer.projection
                    + answer.pulay+answer.nuclear, atol=1.e-15)
    selected = full.gradient([2, 0])
    assert_allclose(selected, answer.total[[2, 0]], atol=1.e-12)
    blocked = pc.solve(mol, block_size=1, max_memory=2., dm0=full.density, conv_tol_grad=2.e-9)
    assert_allclose(blocked.gradient([2, 0]), selected, rtol=1.e-8, atol=3.e-9)
    for atoms in ([3], [False], [-1], [2, 2], []):
        with pytest.raises(ValueError, match='indices'):
            full.gradient(atoms)
    with pytest.raises(TypeError):
        full.gradient(components='yes')
    full.integrals.mol.set_nuc_mod(0, 15.)
    with pytest.raises(ValueError, match='rebuild'):
        full.gradient()


def test_one_electron_limit_and_ghost_gradient():
    mol = gto.M(atom='H .1 -.3 .4; ghost-H .2 .1 -.42', basis='6-31g', spin=1, verbose=0)
    x = pc.solve(mol, conv_tol_grad=1.e-9)
    a = x.gradient(components=True)
    assert_allclose(a.interaction, 0., atol=1.e-13)
    assert_allclose(a.projection, 0., atol=1.e-13)
    assert_allclose(a.total[0], -a.total[1], atol=1.e-13)
    assert np.linalg.norm(a.total[1]) > 1.e-6
    model = scalar_rel.scalar_relativistic(scf.UHF(mol), 'x2c')
    model.run(conv_tol=1.e-12)
    assert_allclose(a.total, model.Gradients().kernel(), atol=2.e-9, rtol=0.)


def test_nr_limit():
    mol = grad.system('lih')
    hf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-9)
    opts = dict(dm0=hf.make_rdm1(), light_speed=1.e5, conv_tol_grad=2.e-9)
    a = pc.solve(mol, **opts).gradient(components=True)
    assert_allclose(a.projection, 0., atol=5.e-11, rtol=0.)
    assert_allclose(a.total, hf.Gradients().kernel(), atol=5.e-9, rtol=0.)


def test_uniform_field_covariance():
    mol = ref.cluster()
    f = np.array([.001, -.002, .004])
    opts = dict(conv_tol=1.e-13, conv_tol_grad=2.e-9, light_speed=15.)
    x = pc.solve(mol, field=f, origin=ref.ORIGIN, **opts)
    a = x.gradient(components=True)
    rotation = np.linalg.qr(np.random.default_rng(724).normal(size=(3, 3)))[0]
    m = mol.set_geom_(mol.atom_coords() @ rotation, unit='Bohr', inplace=False)
    y = pc.solve(m, field=f @ rotation, origin=ref.ORIGIN @ rotation, **opts)
    b = y.gradient(components=True)
    for key in ('one', 'interaction', 'projection', 'pulay', 'nuclear', 'total'):
        assert_allclose(getattr(b, key), getattr(a, key) @ rotation, atol=2.e-8, rtol=0.)
    z = pc.solve(mol, field=f, origin=-ref.ORIGIN, dm0=x.density, **opts)
    assert_allclose(z.gradient(), a.total, atol=3.e-9, rtol=0.)


@pytest.mark.parametrize('label', ['cluster', 'lih'])
def test_orbital_newton_and_jacobian(label):
    from electrolites._x2c_orbitals import Rotations, polish

    x = pc.solve(grad.system(label), conv_tol_grad=1.e-9)
    rot = Rotations(x.integrals, x.mo_coeff, x.mo_occ)
    z = np.random.default_rng(43).normal(size=rot.dim)
    z /= np.linalg.norm(z)
    h = rot.jacobian()
    assert_allclose(h, h.T, atol=1.e-13)

    def gradient(step):
        return Rotations(x.integrals, rot.move(step*z), x.mo_occ).grad
    fd = (gradient(1.e-5)-gradient(-1.e-5))/(2.e-5)
    assert_allclose(fd, h @ z, atol=2.e-9, rtol=0.)
    energy, _, c, n = polish(x.integrals, rot.move(1.e-5*z), x.mo_occ, 1.e-12, 2.e-9, 6)
    assert n < 5 and Rotations(x.integrals, c, x.mo_occ).norm < 2.e-9
    assert_allclose(energy+x.e_nuclear-x.integrals.mol.energy_nuc(), x.e_tot,
                    atol=2.e-11, rtol=0.)
    with pytest.raises(RuntimeError, match='outside'):
        polish(x.integrals, rot.move(.05*z), x.mo_occ, 1.e-12, 2.e-9, 6)
    with pytest.raises(ValueError, match='newton_cycles'):
        pc.solve(x.integrals, newton_cycles=-1)


def test_near_singular_pi_rotation():
    mol = grad.system('oh')
    f = ref.DIRECTION*.01
    kw = dict(field=f, origin=ref.ORIGIN, conv_tol=1.e-12,
              conv_tol_grad=2.e-9, newton_cycles=8)
    x = pc.solve(mol, **kw)
    d = np.zeros((2, 3))
    d[0, 1] = .001
    s = pc.solve(grad.displaced(mol, d), dm0=x.density, max_cycle=24, **kw)
    assert s.residual < 2.e-8
    assert_allclose(s.e_tot, -75.4362162453726+s.e_nuclear-s.integrals.mol.energy_nuc(),
                    atol=1.e-10, rtol=0.)
