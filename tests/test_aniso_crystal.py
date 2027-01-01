"""Fractional main axes, the direct-cell metric and degenerate spaces."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from electrolites import aniso, qdpt


# Baughman, Shane & McCormick, Acta Cryst. E67, m1. DOI 10.1107/S1600536810048749.
CELL = [6.9179, 8.2866, 13.4395, 72.188, 87.292, 69.045]
CO = [.08521, .39063, .24591]
SITES = [CO, [-.07188, .25750, .37896], [.28898, .16529, .17970],
         [.30208, .48322, .31660], [-.12874, .63518, .12131]]
ROTATION = Rotation.from_rotvec([.7, -1.1, .35]).as_matrix()


def test_published_triclinic_tetrachloridocobaltate():
    """Preserve signed images of the four ligands. Compare with published Table 1."""
    cell = aniso.CrystalCell(CELL)
    sites = np.array(SITES).T
    xyz = cell.cartesian_angstrom(sites)
    assert_allclose(cell.fractional(xyz), sites, atol=1e-15, rtol=0)
    assert_allclose(cell.volume_angstrom3, 683.31, atol=.005, rtol=0)
    # Independent Cartesian frame from ASE 3.27 cellpar_to_cell.
    assert_allclose(xyz[:, 0], [1.90327893276580, 4.04565971044192, 3.13879038682245],
                    atol=1e-13, rtol=0)
    bonds = xyz[:, 1:] - xyz[:, :1]
    lengths = np.linalg.norm(bonds, axis=0)
    assert_allclose(lengths, [2.2500, 2.2980, 2.2686, 2.2615], atol=.00011, rtol=0)
    unit = bonds / lengths
    angles = np.degrees(np.arccos((unit.T @ unit)[np.triu_indices(4, 1)]))
    assert_allclose(angles, [106.29, 106.99, 115.50, 107.06, 112.81, 107.76],
                    atol=.0064, rtol=0)


def test_endpoints_reciprocal_basis_and_rotation():
    cell = aniso.CrystalCell(CELL)
    # Independent direct vectors from ASE, reciprocal rows from cross products.
    a = np.array([6.9179, 0., 0.])
    b = np.array([2.96357493, 7.73853754, 0.])
    c = np.array([.63496156, 4.15906142, 12.76398026])
    reciprocal = np.array([np.cross(b, c), np.cross(c, a), np.cross(a, b)]) / (a @ np.cross(b, c))
    out = cell.axes([1., 2., 4.], ROTATION, CO)
    assert out.resolved.all()
    assert out.groups == ((0,), (1,), (2,))
    assert_allclose(out.fractional, reciprocal @ ROTATION, atol=2e-10, rtol=0)
    assert_allclose(out.fractional.T @ cell.metric @ out.fractional, np.eye(3), atol=2e-15)
    for sign, sites in [(1, out.positive), (-1, out.negative)]:
        delta = sites - np.array(CO)[:, None]
        assert_allclose(cell.cartesian_angstrom(delta), sign * ROTATION, atol=1e-15)
        assert_allclose(np.linalg.norm(cell.cartesian_angstrom(delta), axis=0), 1.)
    assert out.negative.min() < 0 or out.positive.min() < 0
    r = Rotation.from_rotvec([.18, -.54, .87]).as_matrix()
    cell2 = aniso.CrystalCell(CELL, rotation=r)
    out2 = cell2.axes(out.values, r @ ROTATION, CO)
    assert_allclose(out2.positive, out.positive, atol=1e-15, rtol=0)
    assert_allclose(out2.projectors, out.projectors, atol=1e-15, rtol=0)
    shifted = cell.axes(out.values, -ROTATION, np.array(CO) + 2, distance_angstrom=2.)
    assert_allclose(shifted.positive, 2 + 2*out.negative - np.array(CO)[:, None])
    assert_allclose(shifted.projectors, out.projectors)


def test_metric_projectors_and_unresolved_axes():
    cell = aniso.CrystalCell(CELL)
    # Nonconsecutive components 0 and 2 span the same plane after mixing.
    a = cell.axes([2., -4., 2.], ROTATION, CO)
    mix = Rotation.from_rotvec([0., .73, 0.]).as_matrix()
    b = cell.axes([2., -4., 2.], ROTATION @ mix, CO)
    assert a.groups == ((0, 2), (1,))
    assert a.resolved.tolist() == [False, True, False]
    assert np.linalg.norm(a.positive - b.positive) > .05
    assert_allclose(a.projectors, b.projectors, atol=2e-15)
    assert_allclose(a.cartesian_projectors, b.cartesian_projectors, atol=2e-15)
    assert_allclose(a.projectors.sum(axis=0), np.eye(3), atol=2e-15)
    for group, pf, pc in zip(a.groups, a.projectors, a.cartesian_projectors):
        u = a.fractional[:, group]
        assert_allclose(pf, u @ u.T @ cell.metric, atol=2e-15)
        assert_allclose(pf @ pf, pf, atol=2e-15)
        assert_allclose(pf.T @ cell.metric, cell.metric @ pf, atol=2e-14)
        assert_allclose(cell.matrix_angstrom @ pf, pc @ cell.matrix_angstrom, atol=2e-14)
        assert_allclose(np.trace(pf), len(group))
    assert np.linalg.norm(a.projectors[0].T - a.projectors[0]) > .1
    iso = cell.axes([0, 0, 0], ROTATION, CO)
    assert not iso.resolved.any()
    assert iso.groups == ((0, 1, 2),)
    assert_allclose(iso.projectors[0], np.eye(3), atol=2e-15)
    chain = cell.axes([0., .75, 1.5], ROTATION, CO, atol=1., rtol=0.)
    assert chain.groups == ((0, 1), (2,))
    assert cell.axes([0., 1e-7, 2.], ROTATION, CO).groups == ((0, 1), (2,))
    assert cell.axes([0., 1e-7, 2.], ROTATION, CO, rtol=0.).resolved.all()


def test_lab_axes_independent_of_chosen_pseudospin_gauge():
    spin = qdpt._spin(1.5)
    g = ROTATION @ np.diag([1.8, 2., 3.7]) @ ROTATION.T
    orbital = np.einsum('ab,bij->aij', g - aniso.GE*np.eye(3), spin)
    h = 7*spin[2] @ spin[2] + .2*(spin[0] @ spin[0] - spin[1] @ spin[1])
    model = aniso.SpinOrbitModel.from_hamiltonian(h, spin, orbital)
    pseudo = aniso.pseudospin(model, 0, 4, operator='spin', axes=np.eye(3))
    out = aniso.crystal_axes(pseudo, CELL, CO)
    assert_allclose(out.values, [1.8, 2., 3.7])
    assert_allclose(abs(out.cartesian.T @ ROTATION), np.eye(3), atol=4e-15)
    zfs = aniso.crystal_axes(pseudo.zfs(), aniso.CrystalCell(CELL), CO)
    assert_allclose(zfs.values, [-7/3+.2, -7/3-.2, 14/3])
    assert_allclose(abs(zfs.cartesian), np.eye(3), atol=5e-15)
    # A pure spin has no preferred magnetic line.
    free = aniso.SpinOrbitModel.from_hamiltonian(h, spin)
    iso = aniso.crystal_axes(aniso.pseudospin(free, 0, 4, axes=ROTATION), CELL, CO)
    assert not iso.resolved.any()
    assert_allclose(iso.cartesian_projectors[0], np.eye(3), atol=1e-15)


def test_orthorhombic_and_hexagonal():
    out = aniso.CrystalCell([2., 4., 5., 90, 90, 90]).axes([1, 2, 3], np.eye(3), [0]*3)
    assert_allclose(out.positive, np.diag([.5, .25, .2]), atol=1e-15)
    # ORCA manual cell, analytic inverse of its hexagonal basal plane.
    cell = aniso.CrystalCell([12.977, 12.977, 16.573, 90., 90., 120.])
    out = cell.axes([1, 2, 3], np.eye(3), [.666667, .333333, .20413])
    t = 1/(np.sqrt(3)*12.977)
    assert_allclose(out.fractional, [[1/12.977, t, 0], [0, 2*t, 0], [0, 0, 1/16.573]],
                    atol=1e-15)


@pytest.mark.parametrize('bad', [CELL[:5], [-1, 2, 3, 90, 90, 90], [1, 1, 1, 0, 90, 90],
                                  [1, 2, 3, 60, 60, 120], [1, 1, 1, 125, 125, 125],
                                  [1, 1, 1, 10, 20, 40], [1, 2, 3, 90, 90, 1e-8],
                                  [1, 1, 1e-13, 90, 90, 90], [np.nan]+CELL[1:]])
def test_bad_cell(bad):
    with pytest.raises(ValueError):
        aniso.CrystalCell(bad)


def test_bad_axis_inputs():
    cell = aniso.CrystalCell(CELL)
    for rotation in (-np.eye(3), np.ones((3, 3)), ROTATION*1j):
        with pytest.raises(ValueError):
            aniso.CrystalCell(CELL, rotation=rotation)
    good = dict(values=[1, 2, 3], axes=np.eye(3), center=CO)
    for key, val in (('axes', np.ones((3, 3))), ('values', [1., np.inf, 2.]),
                     ('center', [0, 0]), ('center', [1j]*3), ('distance_angstrom', 0),
                     ('distance_angstrom', np.nan), ('rtol', -1.), ('atol', np.nan)):
        with pytest.raises(ValueError):
            cell.axes(**{**good, key: val})
    with pytest.raises(TypeError):
        aniso.crystal_axes(object(), cell, CO)
    with pytest.raises(ValueError):
        cell.fractional(np.ones((2, 3)))


def test_orca_cartesian_and_independent_reciprocal_conversion():
    import json
    from benchmarks.aniso_crystal import DATA, compare

    data = json.loads(DATA.read_text())
    assert {'H2O+', 'CoH2', 'CoCl4(2-)'} <= data.keys()
    crystal = data['CoCl4(2-)']
    assert crystal['cell'] == CELL and crystal['center'] == CO
    lines = crystal['input'].split('*xyz -2 4')[1].strip().splitlines()
    xyz = np.array([line.split()[1:] for line in lines[:5]], float)
    sites = aniso.CrystalCell(CELL).fractional(xyz.T).T
    assert_allclose(sites, SITES, atol=1e-14, rtol=0)
    for name, row in data.items():
        errors = compare(row)
        assert set(errors) == ({'g'} if name == 'H2O+' else {'g', 'D'})
        for key, result in errors.items():
            assert result['main value'] < (5.1e-9 if key == 'g' else .00051)
            assert result['Cartesian'] < 5.1e-7
            assert result['site from rounded Cartesian'] < 1.5e-7
            assert result['site from full precision'] < 1e-15


def test_rotated_cells_against_ase():
    Cell = pytest.importorskip('ase.cell').Cell
    rng = np.random.default_rng(38217)
    for _ in range(500):
        params = np.r_[rng.uniform(3., 26., 3), rng.uniform(52., 117., 3)]
        if params[3:].sum() > 345 or 2*max(params[3:]) > params[3:].sum()-5:
            continue
        q = Rotation.from_rotvec(rng.standard_normal(3)).as_matrix()
        base = Cell.fromcellpar(params)
        cell = aniso.CrystalCell(params, rotation=q)
        center = rng.uniform(-.5, 1.2, 3)
        directions = Rotation.from_rotvec(rng.standard_normal(3)).as_matrix()
        axes = cell.axes([.7, .7, 1.8], directions, center)
        mix = Rotation.from_rotvec([0, 0, rng.standard_normal()*np.pi]).as_matrix()
        other = cell.axes([.7, .7, 1.8], directions @ mix, center)
        xyz = (q.T @ directions).T + base.cartesian_positions(center)
        assert_allclose(axes.positive, base.scaled_positions(xyz).T, rtol=0, atol=2e-14)
        assert_allclose(axes.projectors, other.projectors, rtol=0, atol=2e-14)
