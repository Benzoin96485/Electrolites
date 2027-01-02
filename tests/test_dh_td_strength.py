"""Fixed-density strengths at two frequencies, including signed and dark lines."""
import json

import numpy as np
import pytest

from benchmarks import dh_td_strength as bench, dh_td_strength_orca as external
from electrolites import cis_d, dh_td_strength, ecd, ops

POINT = np.array([.31, -.72, .28])


@pytest.mark.parametrize('case', list(bench.CASES))
def test_independent_ao_and_frequency(case):
    td, opts = bench.prepare(case)
    e = td.e.copy()
    result = dh_td_strength.analyze(td, origin=POINT, **opts)
    parent, analysis = result['parent'], result['doubles_result']
    assert result['energy_only']
    assert result['backend'] == parent['backend'] == 'cpu'
    assert analysis['parent_fit'] == bench.CASES[case].get('fit', 'conventional')
    np.testing.assert_array_equal(td.e, e)
    np.testing.assert_array_equal(parent['energy'], e)
    np.testing.assert_array_equal(result['energy'], analysis['excitation'])
    np.testing.assert_array_equal(result['energy'], e + result['correction'])
    for row in (result, parent):
        assert max(row['root_residual']) < 1.e-8
        expected = bench.expected(td, row['energy'], POINT)
        for key, value in expected.items():
            np.testing.assert_allclose(row[key], value, atol=1.e-13, rtol=0., err_msg=key)
        if row['singlet'] is None:
            np.testing.assert_allclose(row['spin_weight'].sum(axis=1), 1., atol=1.e-14, rtol=0.)
            assert ('s2' in row) == row['tda']
            assert row['reference_s2'] == analysis['reference_s2']
            if row['tda']:
                np.testing.assert_allclose(row['s2'], analysis['s2'], atol=1.e-13, rtol=0.)
        else:
            np.testing.assert_allclose(row['donor_weight'].sum(axis=1), 1., atol=1.e-14, rtol=0.)
            if not row['singlet']:
                for key in row:
                    if key.startswith(('f_', 'R_')) or key in external.VECTORS:
                        np.testing.assert_array_equal(row[key], 0.)
    for key in (*external.VECTORS, 'quadrupole_length', 'quadrupole_velocity', 'R_length'):
        np.testing.assert_array_equal(result[key], parent[key])
        assert not np.shares_memory(result[key], parent[key])

    ratio = result['energy']/parent['energy']
    powers = {
        1: ('f_length', 'f_magnetic', 'f_quadrupole_velocity', 'f_po', 'f_pm'),
        2: ('f_dm',), 3: ('f_do', 'f_quadrupole_length'),
        -1: ('f_velocity', 'R_velocity'),
    }
    for exponent, terms in powers.items():
        for key in terms:
            np.testing.assert_allclose(result[key], parent[key]*ratio**exponent,
                                       atol=1.e-15, rtol=2.e-14, err_msg=key)


@pytest.mark.parametrize('case', ['cis', 'ucis', 'tda', 'td', 'utda', 'utd'])
def test_native_parent_and_spectrum(case):
    projected, opts = bench.prepare(case)
    td = bench.solve(projected._scf, window='native', tda=bench.CASES[case].get('tda', True))
    raw = ops.analyze(td, origin=POINT, semiclassical=True, angular_points=38)
    result = dh_td_strength.analyze(td, origin=POINT, semiclassical=True, angular_points=38, **opts)
    for key, value in raw.items():
        if key == 'donor_weight':
            continue
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(result['parent'][key], value, atol=2.e-13, rtol=0., err_msg=key)
        else:
            assert result['parent'][key] == value
    assert 'parent' not in raw
    assert {'R_semiclassical', 'R_semiclassical_cgs', 'df_semiclassical'} <= raw.keys()
    for row in (result, result['parent']):
        grid = np.linspace(min(row['energy_ev'])-5., max(row['energy_ev'])+5., 500)
        for model, key in (('dipole', 'f_length'), ('semiclassical', 'f_semiclassical'),
                           ('second', 'f_second_length')):
            strength = ops.spectrum(row, grid, model=model)
            assert sum(strength)*(grid[1]-grid[0]) == pytest.approx(sum(row[key]), abs=1.e-12)
        assert np.isfinite(ecd.spectrum(row, grid)).all()


@pytest.mark.parametrize('case', ['td', 'utd'])
def test_projection_and_rephasing(case):
    td, opts = bench.prepare(case)
    base = dh_td_strength.analyze(td, **opts)
    forward = dh_td_strength.analyze(td, projection='x', **opts)
    assert np.max(abs(forward['energy']-base['energy'])) > 1.e-7
    for key in external.VECTORS:
        np.testing.assert_array_equal(forward[key], base[key])
    # Changing an eigenvector phase reverses all three vectors together.
    x, y = td.xy[1]
    if base['singlet'] is None:
        td.xy[1] = tuple(-t for t in x), tuple(-t for t in y)
    else:
        td.xy[1] = -x, -y
    flipped = dh_td_strength.analyze(td, **opts)
    for key in external.VECTORS:
        np.testing.assert_allclose(flipped[key], np.array([[1.], [-1.], [1.]])*base[key],
                                   atol=3.e-14, rtol=0.)
    for key in (*external.DIPOLE, *external.HIGHER, 'energy'):
        np.testing.assert_allclose(flipped[key], base[key], atol=3.e-14, rtol=0.)


def test_mo_phase_and_root_order():
    td, opts = bench.prepare('td-scs')
    base = dh_td_strength.analyze(td, **opts)
    # Permuted masked orbitals, X and Y. Compensate one occupied and one
    # virtual sign change in the corresponding amplitude rows and columns.
    td._scf.mo_coeff[:, [td.occupied[1], td.virtual[-2]]] *= -1
    for xy in td.xy:
        for part in xy:
            part[1, :] *= -1
            part[:, -2] *= -1
    order = [2, 0, 1]
    td.xy = [td.xy[i] for i in order]
    td.e = td.e[order]
    rephased = dh_td_strength.analyze(td, **opts)
    for key in (*external.VECTORS, *external.DIPOLE, *external.HIGHER, 'energy'):
        np.testing.assert_allclose(rephased[key], base[key][order], atol=2.e-13, rtol=0.)
    np.testing.assert_array_equal(rephased['energy_order'], np.argsort(order)[base['energy_order']-1]+1)


def test_origin_and_wave_vector():
    td, opts = bench.prepare('cis-core')
    a = dh_td_strength.analyze(td, **opts, origin=np.zeros(3), semiclassical=True)
    b = dh_td_strength.analyze(td, **opts, origin=POINT, semiclassical=True)
    for r, s in ((a, b), (a['parent'], b['parent'])):
        m = r['angular_momentum']-np.cross(POINT, r['velocity'])
        np.testing.assert_allclose(s['angular_momentum'], m, atol=1.e-13, rtol=0.)
        for key in ('R_velocity', 'f_second_velocity', 'f_adjusted', *external.WAVE):
            np.testing.assert_allclose(r[key], s[key], atol=1.e-13, rtol=0.)
    # Distinct photon wave vectors. A dipole-only frequency rescaling
    # would keep this product fixed even at large core excitation energies.
    parent = a['parent']
    assert np.max(abs(a['f_semiclassical']*a['energy']
                      - parent['f_semiclassical']*parent['energy'])) > 1.e-10


def test_no_correction_or_multipoles():
    td, opts = bench.prepare('ucis')
    result = dh_td_strength.analyze(td, **opts, scaling=[0]*4, multipoles=False)
    for key in ('energy', 'f_length', 'f_velocity', 'dipole', 'velocity'):
        np.testing.assert_array_equal(result[key], result['parent'][key])
    for row in (result, result['parent']):
        assert 'R_length' not in row and 'angular_momentum' not in row
        assert 'f_second_length' not in row and 'f_semiclassical' not in row


def test_invalid_settings_and_stale_energies():
    td, opts = bench.prepare('cis')
    with pytest.raises(ValueError, match='projection'):
        dh_td_strength.analyze(td, projection='x', **opts)
    with pytest.raises(ValueError, match='four finite'):
        dh_td_strength.analyze(td, scaling=[1.], **opts)
    with pytest.raises(ValueError, match='origin'):
        dh_td_strength.analyze(td, origin=[0., np.inf, 0.], **opts)
    with pytest.raises(ValueError, match='Lebedev'):
        dh_td_strength.analyze(td, semiclassical=True, angular_points=7, **opts)
    a = cis_d.analyze(td, auxbasis=bench.AUX)['components'][0]
    with pytest.raises(ValueError, match='positive finite corrected'):
        dh_td_strength.analyze(td, scaling=-2*td.e[0]*a/(a@a), **opts)
    td.e[0] *= 1.01
    with pytest.raises(ValueError, match='residual'):
        dh_td_strength.analyze(td, **opts)
    td, opts = bench.prepare('td')
    with pytest.raises(ValueError, match='model'):
        dh_td_strength.analyze(td)
    with pytest.raises(ValueError, match='weights'):
        dh_td_strength.analyze(td, **opts, scaling=[1.]*4)


def test_changed_integral_backend_requires_new_scf():
    td, opts = bench.prepare('cis')
    td._scf = td._scf.density_fit(auxbasis='def2-universal-jkfit')
    with pytest.raises(ValueError, match='canonical DF Fock residual'):
        dh_td_strength.analyze(td, **opts)


def test_paired_orca_labels_moments_and_dipoles():
    data = json.loads(external.ARCHIVE.read_text())
    records = list(external.pairs(data))
    assert len(records) == 59
    assert sum(len(r['errors']['phase']) for r in records) == 322
    assert sum(r['parent_order'] != r['corrected_order'] for r in records) == 18
    assert sum(r['errors']['phase'].count(-1) for r in records) == 35
    for row in records:
        for key in external.VECTORS:
            assert np.max(np.abs(row['errors'][key])) < 6.e-9
        for key in external.DIPOLE:
            assert np.max(np.abs(row['errors'][key])) < 1.e-9
        for kind in ('corrected', 'parent'):
            record = data['cases'][row['case']][kind]
            np.testing.assert_array_equal(record['order'], np.argsort(record['energy'])+1)


def test_near_crossing_and_integral_switch():
    names = ('crossing_left', 'crossing_center', 'crossing_right', 'crossing_ri-j', 'crossing_ri-jk')
    for case, row in zip(names, external.compare(cases=names)):
        assert row['case'] == case
        c, p = row['corrected'], row['parent']
        assert p['energy'][1] < p['energy'][2]
        assert (c['energy'][1] > c['energy'][2]) == (case in names[1:3])
        assert c['f_length'][2] > 20*c['f_length'][1]
        assert np.sign(c['R_velocity'][2]) == -np.sign(c['R_velocity'][1])
        if case == 'crossing_center':
            assert c['energy'][1]-c['energy'][2] < 1.e-7
        for kind, errors in row['errors'].items():
            for key in (*external.VECTORS, *external.DIPOLE, *external.WAVE, *external.HIGHER):
                assert np.max(np.abs(errors[key])) < 2.e-7, (case, kind, key)


def test_magnetic_line_and_tiny_dipole():
    names = ('weak_planar', 'weak_tiny', 'weak_small')
    planar, tiny, small = [row['corrected'] for row in external.compare(cases=names)]
    assert planar['f_length'][0] < 1.e-22
    assert 1.e-13 < tiny['f_length'][0] < 1.e-12
    assert small['f_length'][0]/tiny['f_length'][0] == pytest.approx(1.e4, rel=1.e-4)
    # The electric dipole vanishes in the plane. The finite-wavelength
    # amplitude and axial angular momentum are still measurable in this model.
    assert planar['f_semiclassical'][0] == pytest.approx(1.83388e-6, rel=1.e-5)
    assert abs(planar['angular_momentum'][0][2]) > 1.
    fixture = json.loads(external.ARCHIVE.read_text())['cases']['weak_tiny']['corrected']
    assert fixture['f_length'][0] == fixture['f_velocity'][0] == 0.
    assert np.linalg.norm(fixture['dipole'][0]) > 2.e-6


def test_orca_separate_transformation_fit():
    standard = external.transformed(auxbasis='def2-universal-jkfit')
    separate = external.transformed(auxbasis=bench.AUX)
    assert (standard['naux'], separate['naux']) == (190, 124)
    for kind in ('corrected', 'parent'):
        assert np.max(np.abs(standard['errors'][kind]['f_velocity'])) > 1.e-4
        assert np.max(np.abs(separate['errors'][kind]['f_velocity'])) < 1.e-7
        assert np.max(np.abs(separate['errors'][kind]['energy'])) < 1.e-8


def test_chiral_reflection():
    from pyscf import gto
    mol = gto.M(atom=bench.PER, basis='6-31g', verbose=0)
    reflection = np.diag([-1., 1., 1.])
    mirror = mol.set_geom_(mol.atom_coords() @ reflection, unit='Bohr', inplace=False)
    rows = []
    for geometry in (mol, mirror):
        td = bench.solve(bench.build(geometry))
        rows.append(dh_td_strength.analyze(td, auxbasis=bench.AUX, semiclassical=True))
    for left, right in (rows, [r['parent'] for r in rows]):
        # Polar vectors transform by O, axial ones by det(O)*O.
        target = {k: left[k] @ reflection for k in external.VECTORS}
        target['angular_momentum'] *= -1
        signs = external.phase(target, right)
        for key, value in target.items():
            np.testing.assert_allclose(right[key]*signs[:, None], value, atol=1.e-10, rtol=0.)
        for key in ('energy', 'f_length', 'f_velocity', *external.HIGHER, 'f_semiclassical'):
            np.testing.assert_allclose(left[key], right[key], atol=1.e-10, rtol=0.)
        for key in ('R_length', 'R_velocity', 'R_semiclassical', 'df_semiclassical'):
            assert np.max(abs(left[key])) > 1.e-6
            np.testing.assert_allclose(left[key], -right[key], atol=1.e-10, rtol=0.)


def test_uhf_masked_spin_orbital_phase():
    td, opts = bench.prepare('ucis-scs')
    base = dh_td_strength.analyze(td, **opts)
    for spin in (0, 1):
        td._scf.mo_coeff[spin, :, td.occupied[spin][-1]] *= -1
        td._scf.mo_coeff[spin, :, td.virtual[spin][spin]] *= -1
        for x, y in td.xy:
            x[spin][-1, :] *= -1
            x[spin][:, spin] *= -1
        current = dh_td_strength.analyze(td, **opts)
        for key in (*external.VECTORS, *external.DIPOLE, 'energy', 'spin_weight', 's2'):
            np.testing.assert_allclose(base[key], current[key], atol=1.e-13, rtol=0.)


def test_independent_origin_diagnostic():
    from benchmarks.dh_td_strength_controls import ops_controls
    cases = ['water-o-rhf-tda-zero', 'water-o-rhf-tda-shift']
    zero, shifted = list(ops_controls(cases))
    for control in (zero, shifted):
        assert np.max(np.abs(control['remaining'])) < 3.e-9
    assert abs(zero['difference'][2] - shifted['difference'][2]) > 1.e-5


@pytest.mark.parametrize('model,tda', [(None, True), ('B2PLYP', False)])
def test_closed_shell_spin_sum(model, tda):
    from pyscf import gto, scf
    mol = gto.M(atom=bench.WATER, basis='6-31g', verbose=0)
    mf = bench.build(mol, model, level=0)
    unrestricted = scf.addons.convert_to_uhf(mf) if model is None else mf.to_uks().set(converged=True)

    def analyze(parent, singlet=True):
        td = bench.solve(parent, tda=tda, singlet=singlet, nroots=5)
        return dh_td_strength.analyze(td, model, auxbasis=bench.AUX, origin=POINT)

    u = analyze(unrestricted)
    channels = [analyze(mf, s) for s in (True, False)]
    e = np.concatenate([q['parent']['energy'] for q in channels])
    visited = set()
    for k, w in enumerate(u['parent']['energy']):
        j = int(np.argmin(abs(e-w)))
        assert abs(e[j]-w) < 1.e-10
        spin, i = divmod(j, 5)
        visited.add(spin)
        reference = channels[spin]
        if tda:
            assert u['s2'][k] == pytest.approx(2.*spin, abs=1.e-10)
        for key in ('energy', *external.DIPOLE):
            assert u[key][k] == pytest.approx(reference[key][i], abs=1.e-10)
        if spin:
            assert abs(u['f_length'][k]) < 1.e-20
            assert abs(u['f_velocity'][k]) < 1.e-20
    assert visited == {0, 1}


def test_small_positive_frequency_wave_limit():
    """Artificial scales exercise the k→0 path without setting k to zero."""
    from pyscf import gto
    mol = gto.M(atom=bench.PER, basis='6-31g', verbose=0)
    td = bench.solve(bench.build(mol), nroots=1)
    terms = cis_d.analyze(td, auxbasis=bench.AUX)['components'][0]
    scaling = (1.e-5-td.e[0])*terms/(terms@terms)
    r = dh_td_strength.analyze(td, auxbasis=bench.AUX, scaling=scaling, semiclassical=True)
    assert r['energy'][0] == pytest.approx(1.e-5, abs=1.e-15)
    assert r['f_velocity'][0] > 1.
    assert abs(r['R_velocity'][0]) > 1.
    assert r['f_semiclassical'][0] == pytest.approx(r['f_velocity'][0], rel=1.e-10)
    assert r['R_semiclassical'][0] == pytest.approx(r['R_velocity'][0], rel=1.e-10)
    wave = dh_td_strength.analyze(td, auxbasis=bench.AUX, scaling=scaling, semiclassical=True,
                                  multipoles=False)
    for observed, expected in ((wave, r), (wave['parent'], r['parent'])):
        assert 'R_length' not in observed
        for key in (*external.WAVE, 'df_semiclassical'):
            np.testing.assert_allclose(observed[key], expected[key], atol=1.e-13, rtol=0.)
