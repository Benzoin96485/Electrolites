"""Real-space charge partitions on NumPy, including independent integrations."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks.population_analysis import CASES, errors, reference
from electrolites import stockholder


@pytest.fixture(scope='module')
def water():
    return reference('water')[0]


def test_mbis_orca_moments(water):
    x = stockholder.mbis(water)
    diff = errors(x, CASES['water']['mbis'])
    assert max(diff.values()) < 3e-5, diff
    assert x['change'] <= 1e-8
    assert x['backend'] == 'cpu'
    assert np.all(x['shell_width'] > 0)
    np.testing.assert_array_equal(x['shell_atom'], [0, 0, 1, 2])
    np.testing.assert_allclose(np.bincount(x['shell_atom'], x['shell_population']),
                               x['population'], atol=3e-8, rtol=0)


def test_hirshfeld_direct_spherical_atoms_and_spin():
    from pyscf.scf.atom_hf import get_atm_nrhf
    mol = gto.M(atom='O 0 0 0; H 0 0 .98', spin=1, basis='def2-svp', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-11)
    grid = dft.gen_grid.Grids(mol)
    grid.level = 1
    grid.build()
    x = stockholder.hirshfeld(mf, grids=grid, block_size=1079, proatoms='spherical_hf')
    assert x['proatoms'] == 'spherical_hf'
    # Independently contract the unsplit grid with occupied atomic and
    # molecular orbitals. O and H have the same ground and SAD occupations.
    refs = get_atm_nrhf(mol)
    ao = mol.eval_gto('GTOval_sph', grid.coords)
    pro = []
    for i, (_, _, start, stop) in enumerate(mol.aoslice_by_atom()):
        _, _, c, occ = refs[mol.atom_symbol(i)]
        pro.append((ao[:, start:stop] @ c)**2 @ occ)
    den = np.sum(pro, axis=0)
    w = np.array(pro) / np.where(den > 0, den, 1.)
    orbital = (ao @ mf.mo_coeff)**2
    np.testing.assert_allclose(x['population'], w @ (grid.weights * (orbital @ mf.mo_occ)),
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(x['spin'], w @ (grid.weights * (orbital @ (mf.mo_occ == 1))),
                               atol=1e-10, rtol=0)
    assert abs(x['total_spin'] - x['spin_error'] - 1) < 1e-9


@pytest.mark.parametrize('name', ['water', 'cucl2'])
def test_molecular_sums_and_grid_dipoles(name, water):
    mf = water if name == 'water' else reference(name)[0]
    mol = mf.mol
    data = stockholder.analyze(mf)
    assert data['hirshfeld']['proatoms'] == 'orca7'
    err = errors(data['hirshfeld'], CASES[name]['hirshfeld'])
    assert max(err.values()) < 3e-5, err
    diff = errors(data['mbis'], CASES[name]['mbis'])
    assert max(diff['charges'], diff['spin']) < 1e-4, diff
    dipole = mf.dip_moment(unit='AU', verbose=0)
    for x in data.values():
        assert abs(sum(x['charges'])-mol.charge+x['electron_error']) < 1e-10
        assert abs(sum(x['spin'])-mol.spin-x['spin_error']) < 1e-10
        assert abs(x['electron_error']) < 1e-4
        assert abs(x['spin_error']) < 1e-4
        grid_dipole = x['dipole'].sum(axis=0) + x['charges'] @ mol.atom_coords()
        np.testing.assert_allclose(grid_dipole, dipole, atol=2e-4, rtol=0)
        assert np.all(x['radial3'] > 0)
        for key in ('quadrupole', 'octupole'):
            t = x[key]
            for k in range(2, t.ndim):
                np.testing.assert_array_equal(t, t.swapaxes(1, k))


def test_rotation_and_translation_of_all_moments(water):
    grid = dft.gen_grid.Grids(water.mol)
    grid.level = 1
    grid.build()
    perm = [1, 2, 0]
    shift = np.array([1.3, -3.5, 2.8])
    new = water.mol.set_geom_(water.mol.atom_coords()[:, perm]+shift, unit='Bohr', inplace=False)
    mf = scf.RHF(new).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    moved = SimpleNamespace(coords=grid.coords[:, perm]+shift, weights=grid.weights)
    data = stockholder.analyze(water, grids=grid, block_size=2191)
    other = stockholder.analyze(mf, grids=moved)
    for method, x in data.items():
        for key in ('charges', 'radial3', 'dipole', 'quadrupole', 'octupole'):
            ref = x[key]
            for k in range(1, ref.ndim):
                ref = np.take(ref, perm, axis=k)
            np.testing.assert_allclose(other[method][key], ref, atol=2e-7, rtol=0)


def test_single_site_mbis_analytic_update():
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto3g', verbose=0)
    mf = scf.UHF(mol).run()
    coords = np.array([[.3, 0, 0], [0, -.9, 0], [1.7, 0, 0]])
    weights = np.array([.25, .5, .25])
    rho = mol.eval_gto('GTOval_sph', coords)[:, 0]**2
    grid = SimpleNamespace(coords=coords, weights=weights/rho)
    x = stockholder.mbis(mf, grids=grid, block_size=1)
    assert abs(x['valence_width'][0] - np.dot([.3, .9, 1.7], weights)/3) < 1e-12
    assert abs(x['spin'][0]-1) < 1e-12
    np.testing.assert_allclose(x['dipole'][0], -weights @ coords, atol=1e-12)
    for i, j, k in np.ndindex(3, 3, 3):
        assert abs(x['octupole'][0, i, j, k] + weights @ (
            coords[:, i]*coords[:, j]*coords[:, k])) < 1e-12


def test_reference_shells():
    owner, n, w = stockholder._initial_shells([1, 26, 29])
    np.testing.assert_array_equal(n, [1, 2, 8, 14, 2, 2, 8, 18, 1])
    np.testing.assert_allclose(w[owner == 1], np.geomspace(.5/26, .5, 4))


@pytest.mark.parametrize('kwargs', [dict(block_size=0), dict(max_cycle=-1), dict(tol=np.nan),
                                   dict(methods=[]), dict(methods=['unknown'])])
def test_invalid_options(water, kwargs):
    with pytest.raises(ValueError):
        stockholder.analyze(water, **kwargs)


def test_refuse_invalid_density_and_nonconvergence(water):
    with pytest.raises(RuntimeError, match='did not converge'):
        stockholder.mbis(water, max_cycle=1, level=0)
    with pytest.raises(ValueError, match='symmetric'):
        stockholder.mbis(water, dm=np.arange(water.mol.nao**2).reshape((water.mol.nao,)*2))
    with pytest.raises(NotImplementedError, match='real'):
        stockholder.mbis(water, dm=water.make_rdm1().astype(complex))
    mol = gto.M(atom='H 0 0 0; ghost-H 0 0 1', spin=1, basis='sto3g', verbose=0)
    with pytest.raises(NotImplementedError, match='ghost'):
        stockholder.mbis(scf.UHF(mol))


def test_unconverged_reference_and_explicit_density(water):
    trial = scf.RHF(water.mol)
    with pytest.raises(ValueError, match='converge'):
        stockholder.analyze(trial)
    x = stockholder.mbis(trial, dm=water.make_rdm1(), level=0, moments=False)
    assert 'dipole' not in x
    bad = SimpleNamespace(coords=np.zeros((1, 3)), weights=np.array(1.))
    with pytest.raises(ValueError, match='grid'):
        stockholder.mbis(water, grids=bad)


def test_unconverged_ecp_and_unsupported_cartesian():
    mol = gto.M(atom='Cu 0 0 0', basis='lanl2dz', ecp='lanl2dz', spin=1, verbose=0)
    with pytest.raises(ValueError, match='converge'):
        stockholder.mbis(scf.UHF(mol))
    mol = gto.M(atom='He 0 0 0', basis='cc-pvdz', cart=True, verbose=0)
    with pytest.raises(NotImplementedError, match='spherical'):
        stockholder.hirshfeld(scf.RHF(mol))


def test_orca_profiles_all_elements_and_asymptotes():
    from electrolites._hirshfeld import radial_weights
    # Compare each profile to an H center fixed at the reference radius.
    z = np.arange(1, 37)
    r = np.geomspace(1e-6, 30., 4096)
    weights = radial_weights(np.r_[1, z], np)
    p = weights(np.vstack((np.full_like(r, 1.5), np.tile(r, (len(z), 1)))))
    ratio = p[1:]/p[:1]
    np.testing.assert_allclose(p.sum(axis=0), 1., atol=2e-15, rtol=0)
    assert np.all(np.isfinite(ratio)) and np.all(ratio > 0)
    assert np.all(np.diff(ratio, axis=1) <= 1e-10)
    # Even where every unnormalized density underflows, equal distances
    # from identical atoms give equal fractions.
    far = radial_weights(np.array([1, 1]), np)(np.full((2, 3), 1000.))
    np.testing.assert_array_equal(far, .5)


def test_proatom_choice(water, monkeypatch):
    kwargs = dict(level=1, moments=False)
    a = stockholder.hirshfeld(water, proatoms='orca7', **kwargs)
    b = stockholder.hirshfeld(water, proatoms='spherical_hf', **kwargs)
    assert abs(a['charges'][0]-b['charges'][0]) > .02
    with pytest.raises(ValueError, match='proatoms'):
        stockholder.hirshfeld(water, proatoms='unknown', **kwargs)
    # Do not mix conventions on molecules containing unsupported elements.
    mol = SimpleNamespace(atom_charges=lambda: np.array([1, 106]), has_ecp=lambda: False)
    with pytest.raises(NotImplementedError, match='Mt–Cn'):
        stockholder._hirshfeld_weights(mol, None, 'orca7', np)
    monkeypatch.setattr(stockholder, '_hf_atoms', lambda mol, xp: [])
    with pytest.warns(RuntimeWarning, match='entire molecule'):
        model, _ = stockholder._hirshfeld_weights(mol, None, 'auto', np)
    assert model == 'spherical_hf'


@pytest.mark.parametrize('name', ['cucl2', 'fecl4', 'cuf', 'glycine', 'h2co', 'kbr', 'lif',
                                  'nh2', 'ph3', 'so2', 'water', 'zncl2'])
def test_independent_orca7_profiles(name):
    from benchmarks.atomic_properties import compare, molecule
    from benchmarks.population_analysis import converge
    row = compare(converge(molecule(name)), name, level=5)
    assert abs(row['energy_error']) < 1e-8, row
    assert abs(row['electron_error']) < 2e-6, row
    assert row['spin_error'] < 5e-6, row
    # Preserve the absolute (unnormalized) residuals on the three salts
    # where ORCA's own molecular quadrature loses 4.8e-5 to 2.12e-4 e.
    limit = {'cuf': 5e-5, 'lif': 1.6e-4, 'kbr': 2.2e-4}.get(name, 4e-6)
    assert row['charge_error'] < limit, row


@pytest.mark.parametrize('name', ['pbe-cucl2', 'pbe-nh2', 'pbe-water', 'pbe-zncl2'])
def test_pbe_profiles(name):
    from benchmarks.atomic_properties import compare, reference
    mf = reference(name)
    row = compare(mf, name, level=5)
    assert abs(row['energy_error']) < 1.6e-4, row
    assert abs(row['electron_error']) < 1e-6, row
    assert row['charge_error'] < 5e-6 and row['spin_error'] < 1e-5, row
    if name == 'pbe-cucl2':
        assert abs(mf.spin_square()[0]-.751038) < 1e-5
        # Compare the same non-Aufbau SCF solution as the ORCA output.
        e, occ = mf.mo_energy[1], mf.mo_occ[1]
        assert e[occ > 0].max() > e[occ == 0].min()
