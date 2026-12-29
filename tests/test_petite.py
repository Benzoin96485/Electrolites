"""A02 unique integrals checked independently of the irrep-blocked solver."""
from itertools import product

import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.spatial.transform import Rotation

from electrolites import symmetry


WATER = 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587'


def box(subgroup='D2h'):
    points = [(x*.69, y*.87, z*1.35) for x, y, z in product((-1, 1), repeat=3)]
    mol = gto.M(atom=[('H', pt) for pt in points], basis='sto-3g', verbose=0)
    return symmetry.symmetrize(mol, subgroup=subgroup).mol


def test_cover_once_and_only_evaluate_representatives(monkeypatch):
    mol = box()
    assert mol.nbas == mol.natm == 8
    plan = symmetry.PetiteList(mol)
    assert plan.nquartets == 666
    assert plan.multiplicity.sum() == plan.nquartets
    assert len(plan.quartets) < plan.nquartets / 4
    assert plan.nvalues == len(plan.quartets)
    # Independent enumeration in ordered four-index space. Do not use the
    # representative generator or its packed pair indices for this check.
    x = mol.atom_coords()
    perms = []
    for signs in product((-1, 1), repeat=3):
        dist = np.linalg.norm((x * signs)[:, None] - x, axis=-1)
        perms.append(dist.argmin(axis=1))
    visited = set()
    for quartet, count in zip(plan.quartets, plan.multiplicity):
        images = set()
        for perm in perms:
            a, b, c, d = perm[quartet]
            for i, j in ((a, b), (b, a)):
                for k, h in ((c, d), (d, c)):
                    images.update(((i, j, k, h), (k, h, i, j)))
        distinct = {tuple(sorted((tuple(sorted(q[:2])), tuple(sorted(q[2:]))))) for q in images}
        assert len(distinct) == count and not visited.intersection(images)
        visited.update(images)
    assert len(visited) == mol.nbas**4

    calls = []
    by_shell = mol.intor_by_shell

    def checked(operator, quartet):
        assert operator == 'int2e'
        calls.append(tuple(quartet))
        return by_shell(operator, quartet)

    monkeypatch.setattr(mol, 'intor_by_shell', checked)
    monkeypatch.setattr(mol, 'intor', lambda *a, **k: pytest.fail('dense ERIs'))
    plan.get_jk(np.eye(mol.nao))
    plan.get_jk(2*np.eye(mol.nao))
    assert calls == list(map(tuple, plan.quartets))
    plan.get_jk(np.eye(mol.nao), omega=.33)
    plan.get_jk(np.eye(mol.nao))
    assert len(calls) == 2*len(plan.quartets)
    limited = symmetry.PetiteList(mol, max_memory=(plan.cache_bytes+4)/1e6)
    for w in (0., .33, 0.):
        limited.get_jk(np.eye(mol.nao), omega=w)
    assert len(calls) == 5*len(plan.quartets)


def reference(mol, d, omega=0.):
    with mol.with_range_coulomb(omega):
        g = mol.intor('int2e', aosym='s1')
    return np.einsum('ijkl,...lk->...ij', g, d), np.einsum('ijkl,...jk->...il', g, d)


@pytest.mark.parametrize('group', ['D2h', 'D2', 'C2v', 'C2h', 'C2', 'Cs', 'Ci'])
def test_arbitrary_density(group):
    mol = box(group)
    assert mol.groupname == group
    p = symmetry.PetiteList(mol)
    rng = np.random.default_rng(169)
    d = rng.normal(size=(2, 2, mol.nao, mol.nao))
    d = d + 1j*rng.normal(size=d.shape)
    for a, b in zip(p.get_jk(d), reference(mol, d)):
        np.testing.assert_allclose(a, b, atol=3e-13, rtol=0)
    # An irrep-breaking term can produce a nonzero potential. Projecting
    # the density onto its invariant part would incorrectly discard it.
    d = np.diag([1., -1.] + [0.]*6)
    j, k = p.get_jk(d)
    assert max(np.max(abs(j)), np.max(abs(k))) > .1
    np.testing.assert_allclose([j, k], reference(mol, d), atol=1e-13, rtol=0)


@pytest.mark.parametrize('cart', [False, True])
@pytest.mark.parametrize('align', [False, True])
def test_phases_in_original_frame(cart, align):
    axis = Rotation.from_rotvec([.8, -.47, .33]).as_matrix()
    xyz = np.array([[0, 0, 0], [-.76, 0, .6], [.76, 0, .6]]) @ axis + [1, -2, 1]
    basis = {'H': [[0, [1.3, .7, .8], [.2, .51, .94]], [1, [.5, 1.]]],
             'O': [[0, [.7, 1.]], [2, [.3, 1.]], [3, [.5, 1.]]]}
    raw = gto.M(atom=list(zip('OHH', xyz)), basis=basis, cart=cart, verbose=0)
    mol = symmetry.symmetrize(raw, orient=align).mol
    p = symmetry.PetiteList(mol)
    d = np.random.default_rng(8).normal(size=(mol.nao, mol.nao))
    j, k = p.get_jk(d)
    np.testing.assert_allclose([j, k], reference(mol, d), atol=2e-12, rtol=0)
    assert p.get_jk(d, with_j=False)[0] is None
    assert p.get_jk(d, with_k=False)[1] is None


def test_range_separation():
    mol = box('D2')
    p = symmetry.PetiteList(mol)
    d = np.random.default_rng(82).normal(size=(mol.nao, mol.nao))
    full = p.get_jk(d)
    with mol.with_range_coulomb(.44):
        lr = p.get_jk(d)
        sr = p.get_jk(d, omega=-.44)
        assert mol.omega == .44
        np.testing.assert_allclose(p.get_jk(d, omega=0.), full, atol=1e-13)
    np.testing.assert_allclose(lr, reference(mol, d, .44), atol=1e-13, rtol=0)
    np.testing.assert_allclose(sr, reference(mol, d, -.44), atol=1e-13, rtol=0)
    np.testing.assert_allclose(np.add(lr, sr), full, atol=1e-13, rtol=0)
    assert mol.omega == 0.
    mf = symmetry.adapt(scf.hf.RHF(mol), petite=True)
    for options in (dict(lr_factor=0.), dict(sr_factor=0.), dict(lr_factor=0., sr_factor=0.)):
        k = mf.get_k(mol, d, hermi=0, omega=.44, **options)
        np.testing.assert_array_equal(k, np.zeros_like(d))
    combined = mf.get_k(mol, d, hermi=0, omega=.44, lr_factor=.66, sr_factor=.21)
    np.testing.assert_allclose(combined, .66*lr[1]+.21*sr[1], atol=1e-13, rtol=0)


@pytest.mark.parametrize('kind,spin,xc', [
    ('RHF', 0, None), ('UHF', 1, None), ('ROHF', 1, None),
    ('RKS', 0, 'pbe0'), ('UKS', 1, 'cam-b3lyp'), ('ROKS', 1, 'pbe')])
def test_scf(kind, spin, xc):
    mol = symmetry.symmetrize(gto.M(atom=WATER, basis='6-31g', spin=spin,
                                   charge=spin, verbose=0)).mol
    mod = dft if xc else scf
    ref = getattr(mod, kind)(mol)
    raw = getattr(getattr(mod, kind.lower()), kind)(mol)
    mf = symmetry.adapt(raw, petite=True)
    for obj in (ref, mf):
        if xc:
            obj.xc, obj.grids.level = xc, 1
        obj.conv_tol = 1e-10
        obj.kernel()
    assert mf.converged and ref.converged
    assert abs(mf.e_tot - ref.e_tot) < 2e-10
    assert mf.get_irrep_nelec() == ref.get_irrep_nelec()
    assert mf.check_symmetry() < 1e-9
    assert mf._eri is None and mf.petite_list.nvalues > 0
    assert not hasattr(raw, 'petite_list')
    assert not hasattr(mf.undo_symmetry(), 'petite_list')
    assert not hasattr(mf.to_cpu(), 'petite_list')
    assert isinstance(mf.petite_list, symmetry.PetiteList)


def test_errors_and_reset():
    bad = gto.M(atom='H 0 0 0; H 0 0 1', basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='symmetrize'):
        symmetry.PetiteList(bad)
    with pytest.raises(ValueError, match='nontrivial'):
        symmetry.PetiteList(box('C1'))
    mol = box()
    with pytest.raises(ValueError, match='fitted'):
        symmetry.adapt(scf.hf.RHF(mol).density_fit(), petite=True)
    with pytest.raises(MemoryError):
        symmetry.PetiteList(mol, max_memory=.0001)
    with pytest.raises(ValueError, match='max_memory'):
        symmetry.PetiteList(mol, max_memory=-1)
    mf = symmetry.adapt(scf.hf.RHF(mol), petite=True)
    d = np.eye(mol.nao)
    with pytest.raises(ValueError, match='shape'):
        mf.get_jk(dm=d[:-1])
    with pytest.raises(ValueError, match='finite'):
        mf.get_jk(dm=d*np.nan)
    with pytest.raises(ValueError, match='finite'):
        mf.get_jk(dm=d, omega=np.nan)
    for kwargs in (dict(lr_factor=np.nan), dict(sr_factor=np.inf),
                   dict(omega=np.inf, lr_factor=1., sr_factor=1.)):
        with pytest.raises(ValueError, match='finite'):
            mf.get_k(dm=d, **kwargs)
    with pytest.raises(ValueError, match='request'):
        mf.get_jk(dm=d, with_j=False, with_k=False)
    with pytest.raises(ValueError, match='reset'):
        mf.get_jk(mol.copy(), d)
    mf.get_jk(dm=d)
    original = mol._env[mol._atm[1, gto.PTR_COORD]]
    mol._env[mol._atm[1, gto.PTR_COORD]] += 1e-5
    with pytest.raises(ValueError, match='changed'):
        mf.get_jk(dm=d)
    with pytest.raises(ValueError, match='inexact'):
        symmetry.PetiteList(mol)
    mol._env[mol._atm[1, gto.PTR_COORD]] = original
    new = symmetry.symmetrize(bad).mol
    with pytest.raises(ValueError, match='fitted'):
        mf.density_fit()
    mf.converged, mf.symmetry_leak = True, 0.
    mf.mo_coeff = d
    mf.reset()
    assert mf.mo_coeff is d and not mf.converged
    mf.converged, mf.symmetry_leak = True, 0.
    assert mf.reset(new) is mf and mf.petite_list.mol is new
    assert not mf.converged and mf.symmetry_leak is None and mf.mo_coeff is None
    dm = np.eye(new.nao)
    np.testing.assert_allclose(mf.get_jk(dm=dm), reference(new, dm), atol=1e-13)


@pytest.mark.parametrize('angle', [1e-9, 1e-6, 1e-4, np.pi - 1e-7])
@pytest.mark.parametrize('cart', [False, True])
def test_small_rotation(angle, cart):
    raw = gto.M(atom=WATER, basis='6-31g*', cart=cart, verbose=0)
    r = Rotation.from_euler('x', angle).as_matrix()
    raw.set_geom_(raw.atom_coords() @ r, unit='Bohr')
    mol = symmetry.symmetrize(raw, orient=False).mol
    np.testing.assert_allclose(mol.atom_coords(), raw.atom_coords(), atol=2e-14, rtol=0)
    assert mol.groupname == 'C2v'
    # The SALCs and J/K must use the same exact tilt of the symmetry axes.
    h = scf.hf.get_hcore(mol)
    for i, a in enumerate(mol.symm_orb):
        for b in mol.symm_orb[:i]:
            assert np.abs(a.T @ h @ b).max() < 2e-12
    p = symmetry.PetiteList(mol)
    d = np.random.default_rng(7).normal(size=(mol.nao, mol.nao))
    np.testing.assert_allclose(p.get_jk(d), reference(mol, d), atol=2e-13, rtol=0)


@pytest.mark.parametrize('cart', [False, True])
def test_contracted_rotation_on_grid(cart):
    """Independently evaluate two contractions per shell through i."""
    from electrolites._petite import _ao_rotation

    rng = np.random.default_rng(6043)
    points = rng.uniform(-2., 2., (32, 3))
    xyz = rng.normal(size=(2, 3))
    basis = [[ell, [1.3, .3, .7], [.73, -.7, .4]] for ell in range(7)]
    mol = gto.M(atom=list(zip('HH', xyz)), basis={'H': basis}, cart=cart, unit='Bohr', verbose=0)
    op = 'GTOval_cart_deriv1' if cart else 'GTOval_sph_deriv1'
    ao = mol.eval_gto(op, points)
    for axes in (Rotation.random(random_state=rng).as_matrix(),
                 -Rotation.from_euler('x', 1.e-9).as_matrix()):
        moved = mol.set_geom_(xyz @ axes.T, unit='Bohr', inplace=False)
        expected = moved.eval_gto(op, points @ axes.T)
        actual = ao @ _ao_rotation(mol, axes)
        # Gradients carry a Cartesian vector index in addition to the AO index.
        actual[1:] = np.einsum('ij,jkp->ikp', axes, actual[1:])
        np.testing.assert_allclose(actual, expected, atol=2.e-12, rtol=0.)
