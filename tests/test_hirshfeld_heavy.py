"""Heavy elements, effective nuclear charges and bounds on unknown tails."""

from itertools import product
import json
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks import hirshfeld_heavy as heavy
from benchmarks import hirshfeld_heavy_probes as probes
from benchmarks.hirshfeld_profiles import RADII
from electrolites import stockholder
from electrolites._hirshfeld import ELEMENTS, _table, radial_weights


def test_out_of_sample_ratios_and_ecp_pairs():
    data = json.loads(probes.DATA.read_text())
    assert set(map(int, data)) == set(range(37, 119))
    n, ecp, negatives = 0, 0, 0
    for key, row in data.items():
        z = int(key)
        if probes.cores(z):
            ecp += 1
            assert row['spin_diff'] < 2e-14
            assert row['charge_diff'] < 2e-13
        error = probes.compare(z, row)
        if z not in ELEMENTS:
            assert error is None
            assert not np.any(row['ratios'])
            continue
        end = _table()[1][z-1, 1]
        mask = probes.RADII <= end
        n += mask.sum()
        assert np.max(abs(error[mask])) < 1.6e-6, key
        negatives += min(row['ratios']) < 0
    assert (n, ecp, negatives) == (1098, 50, 26)


def test_all_profiles_are_positive_and_preserve_structure():
    grid = np.geomspace(.0001, 19., 8192)
    for z in sorted(ELEMENTS):
        p = radial_weights([z, 1], np)(np.stack([grid, np.full_like(grid, 1.5)]))
        assert np.isfinite(p).all()
        assert_allclose(p.sum(axis=0), 1., atol=3e-16, rtol=0)
        assert np.all(p >= 0.)
        q = p[0]/p[1]
        if z == 43:
            # The outer radial maximum survives new positions
            # and independent exponents in the held-out Tc probes.
            ratios = json.loads(probes.DATA.read_text())['43']['ratios']
            assert ratios[11] > ratios[10]
            assert np.any(np.diff(q) > 0)
        else:
            assert np.max(np.diff(q)) <= 1e-9
    for z in [0, -1, 106, 107, 108, 113, 118, 119, 37.1]:
        with pytest.raises(ValueError, match='atomic numbers'):
            radial_weights([z], np)


def test_bounds_by_enumerating_every_endpoint():
    elements = np.array([80, 1, 17])
    end = _table()[1][elements-1, 1]
    r = np.array([[2., 12., 15., 60., 1000.],
                  [1., 2., 20., 15., 1000.],
                  [2., 4., 5., 30., 1000.]])
    w, low, high = radial_weights(elements, np, tail_bounds=True)(r)
    assert_allclose(w, radial_weights(elements, np)(r))
    assert_allclose(w.sum(axis=0), 1.)
    assert np.all((w >= low-1e-15) & (w <= high+1e-15))
    clipped = np.minimum(r, end[:, None])
    nominal = radial_weights(elements, np)(clipped)
    extreme = []
    for corner in product((0, 1), repeat=3):
        x = nominal*np.where(r > end[:, None], np.array(corner)[:, None], 1.)
        # A corner with no positive density has no defined partition.
        extreme.append(np.divide(x, x.sum(axis=0), out=np.full_like(x, np.nan),
                                 where=x.sum(axis=0) > 0))
    assert_allclose(low, np.nanmin(extreme, axis=0), atol=2e-14)
    assert_allclose(high, np.nanmax(extreme, axis=0), atol=2e-14)
    isolated = radial_weights([86], np, tail_bounds=True)(np.array([[0., 1e3]]))
    assert_allclose(isolated, np.ones((3, 1, 2)))


def test_signed_custom_grid_and_mixed_core_sizes():
    # These Cu sites have identical physical nuclear charges and different
    # effective charges. Equal distances must still give equal weights.
    mol = gto.M(atom='Cu1 0 0 -1; Cu2 0 0 1', unit='Bohr',
                basis={'Cu': [[0, [.002, 1.]]]}, ecp={'Cu1': 'lanl2dz'},
                spin=0, verbose=0)
    assert mol.atom_nelec_core(0) == 10 and mol.atom_nelec_core(1) == 0
    dm = np.array([[[.5, 0.], [0., .1]], [[.1, 0.], [0., .5]]])
    pts = np.array([[1., 0., 0.], [.5, .2, 21.], [0., .5, -24.], [0., 22., 1.]])
    grid = SimpleNamespace(coords=pts, weights=np.array([13., -4., 5., 8.])*1e4)
    mf = scf.RHF(mol)
    x = stockholder.hirshfeld(mf, dm=dm, grids=grid, block_size=2, tail_bounds=True)
    assert x['proatoms'] == 'orca7'
    ao = mol.eval_gto('GTOval_sph', pts)
    a, b = np.einsum('pi,sij,pj->sp', ao, dm, ao)*grid.weights
    charge = mol.atom_charges()
    choices = np.array([[[.5, *row], [.5, *(1.-np.array(row))]]
                        for row in product((0., 1.), repeat=3)])
    for obs, key in [(charge-choices@(a+b), 'charge_bounds'), (choices@(a-b), 'spin_bounds')]:
        assert_allclose(x[key], np.stack((obs.min(axis=0), obs.max(axis=0)), axis=1),
                        atol=2e-13)
    assert_allclose(x['population'].sum(), (a+b).sum(), atol=1e-12)
    assert_allclose(x['charges'], charge-x['population'])
    assert_allclose(x['dipole'].sum(axis=0)-x['population']@mol.atom_coords(),
                    -(a+b)@pts, atol=1e-12)
    with pytest.raises(NotImplementedError, match='all-electron'):
        stockholder.hirshfeld(mf, dm=dm, grids=grid, proatoms='spherical_hf')
    with pytest.raises(NotImplementedError, match='all-electron'):
        stockholder.analyze(mf, dm=dm, grids=grid, proatoms='spherical_hf')


def test_tail_guards():
    m = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    mf = scf.RHF(m)
    with pytest.raises(ValueError, match='tail_bounds'):
        stockholder.mbis(mf, tail_bounds=True)
    with pytest.raises(ValueError, match='tail_bounds'):
        stockholder.hirshfeld(mf, tail_bounds=2)
    with pytest.raises(ValueError, match='tail_bounds'):
        stockholder.hirshfeld(mf, dm=np.array([[2.]]), proatoms='spherical_hf',
                              tail_bounds=True, level=0)
    assert RADII[0] < min(probes.RADII)


@pytest.mark.parametrize('name', ['rbcl', 'srf-tight', 'baf-tight', 'lao-tight', 'hi', 'i2m',
                                  'hgcl2', 'auh-ae', 'pbop-stab'])
def test_independent_molecular_controls(name):
    ref = json.loads(heavy.DATA.read_text())['cases'][name]
    row = heavy.compare(name, ref, 5)
    assert abs(row['count_error']) < 2e-6
    assert abs(row['total_spin_error']) < 2e-7
    assert abs(row['energy_error']) < 1e-7
    for key, bounds in [('charges', 'charge_bounds'), ('spin', 'spin_bounds')]:
        lo, hi = np.array(row[bounds]).T
        assert np.all(lo-1e-11 <= row[key])
        assert np.all(hi+1e-11 >= row[key])
    if name in ('hgcl2', 'auh-ae'):
        # Unstable ORCA grid values at IntAcc 7.5. Check the positive
        # interpolation against a finer grid and a direct grid refinement.
        fineref = json.loads(heavy.DATA.read_text())['grid'][name]['12.0']
        other = heavy.compare(name, fineref, 7)
        assert other['charge_error'] < (7e-5 if name == 'hgcl2' else 4e-4)
        assert_allclose(other['charges'], row['charges'], rtol=0, atol=5e-6)
        assert row['charge_error'] > .002
    elif name.endswith('-tight'):
        # Use tighter orbital convergence to separate the SCF contribution
        # from the charge and spin sum defects on the heavy center.
        assert abs(row['charges'][1]-ref['charges'][1]) < 2e-6
        assert abs(row['spin'][1]-ref['spin'][1]) < 5e-8
        assert_allclose(row['charges'][0]-ref['charges'][0], ref['electron_error'], atol=3e-6)
        assert_allclose(row['spin'][0]-ref['spin'][0], -ref['spin_error'], atol=1e-7)
    else:
        assert row['charge_error'] < 2e-5
        assert row['spin_error'] < 2e-6
