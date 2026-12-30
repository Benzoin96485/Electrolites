"""Isolate cavity screening, Gaussian widths and solute fields in C-PCM."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf
from pyscf.solvent import pcm

from benchmarks import cpcm_born, cpcm_widths as check, triplet_cpcm
from benchmarks import td_cpcm as restricted, utd_cpcm as unrestricted, utd_cpcm_orca
from electrolites import mossbauer, td_point_potential as point


def water(**kw):
    return point.attach(scf.RHF(unrestricted.molecule('water')), **kw)


def test_eleven_orca_grids():
    grids = check.scales()
    assert tuple(grids) == check.SIZES
    assert max(row['error'] for row in grids.values()) < 4.5e-7
    for n, expected in [(590, 4.905), (770, 4.899)]:
        row = grids[n]
        assert abs(row['inferred']-expected) < 1.e-7
        assert row['jpcb2005'] == expected
        assert round(row['jcp2005'], 3) != expected


def test_grid_data_checked(tmp_path):
    path = tmp_path/'widths.json'
    data = json.loads(check.ARCHIVE.read_text())
    data['grids']['590']['points'] -= 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='invalid grid data'):
        check.scales(path)
    data['inputs'] = ''
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='wrong grid archive'):
        check.scales(path)


def test_one_center_born_and_vacuum_energy():
    results = cpcm_born.compare()
    assert tuple(results) == check.SIZES
    assert max(abs(row['jcp2005']) for row in results.values()) < 5.e-13
    assert max(abs(row['residual']) for row in results.values()) < 1.2e-10
    assert 6.19e-5 < results[770]['orca'] < 6.20e-5
    assert 1.16e-5 < results[590]['orca'] < 1.17e-5
    for table in ('jcp2005', 'jpcb2005'):
        row = cpcm_born.solve(770, table)
        assert abs(row['relative']-results[770][table]) < 1.e-12
        if table == 'jpcb2005':
            assert abs(row['delta_e']) < 3.e-11
            assert abs(row['delta_diel']) < 2.e-11
        else:
            assert abs(row['delta_e']) > 7.e-6


def test_davidson_benchmark_requires_flags_and_actual_residual():
    class Trial:
        nstates = 1
        attempts = 0

        def run(self, *, conv_tol, lindep, max_cycle):
            assert self.xy is None
            self.attempts += 1
            self.e = np.array([.5])
            self.xy = [(np.array([1.]), np.array([0.]))]
            self.converged = [self.attempts > 1]

        def gen_vind(self):
            return (lambda x: (.5 if self.attempts == 3 else .500001)*x), None

    obj = Trial()
    assert triplet_cpcm._point_gpu_tdhf(obj, np) is obj
    assert obj.attempts == 3
    with pytest.raises(RuntimeError, match='residual'):
        triplet_cpcm._point_gpu_tdhf(obj, np)


def test_printed_fields_in_independent_dense_solver():
    with np.load(check.wet.ARCHIVE, allow_pickle=False) as data:
        results = check.fixed_fields(data)
    assert results['jcp2005'][0] > 1.e-8
    assert results['jcp2005'][1] > 1.e-8
    assert results['width_only'][0] < 5.2e-9
    for key in ('printed', 'jpcb2005'):
        assert results[key][0] < 9.e-10
        assert results[key][1] < 1.5e-10


@pytest.mark.parametrize('method', ['SWIG', 'ISWIG'])
@pytest.mark.parametrize('custom', [True, False])
def test_width_and_screening_independent_of_backend_table(method, custom):
    initial = pcm.XI.copy()
    setup = dict(surface_discretization_method=method, lebedev_order=17)
    native = water(**setup).with_solvent
    a = water(**setup, switch_cutoff=1.e-7).with_solvent
    b = water(**setup, **check.MATCH).with_solvent
    for obj in (a, b, native):
        obj.r_probe = .12
        if custom:
            obj.radii_table = 1.15*pcm.modified_Bondi
        obj.build()
    keep = native.surface['switch_fun'] >= 1.e-7
    for key in ('grid_coords', 'norm_vec', 'switch_fun', 'weights', 'charge_exp', 'area'):
        assert_allclose(a.surface[key], native.surface[key][keep], atol=3.e-13, rtol=0)
    assert_allclose(a._intermediates['K'], native._intermediates['K'][np.ix_(keep, keep)],
                    atol=1.e-9, rtol=2.e-10)
    assert a.width_table == native.width_table == 'jcp2005'
    assert native.switch_cutoff is None
    s = b.surface
    assert np.all(s['switch_fun'] >= 1.e-7)
    assert_allclose(s['charge_exp']*s['R_vdw']*np.sqrt(s['weights']), 4.901, rtol=1.e-15)
    assert not np.array_equal(s['charge_exp'], a.surface['charge_exp'])
    if method == 'SWIG':
        assert_allclose(s['switch_fun'], a.surface['switch_fun'], rtol=0, atol=1.e-14)
    else:
        assert not np.array_equal(s['switch_fun'], a.surface['switch_fun'])
    assert pcm.XI == initial
    assert mossbauer._solvent_label(native) != mossbauer._solvent_label(a)
    assert 'jpcb2005(switch=1e-07)' in mossbauer._solvent_label(b)


@pytest.mark.parametrize('options,reason', [
    (dict(width_table=None), 'width_table'),
    (dict(width_table='x'), 'width_table'),
    (dict(width_table='jpcb2005', lebedev_order=3), '6 Lebedev'),
    *[(dict(switch_cutoff=v), 'switch_cutoff') for v in
      (False, True, '0.5', 0, 1, -.1, np.nan, np.inf)],
])
def test_invalid_options(options, reason):
    with pytest.raises(ValueError, match=reason):
        water(**options)


def test_distinct_calibration_labels_and_radii_changes():
    sol = water(**check.MATCH).with_solvent
    original = mossbauer._solvent_label(sol)
    sol.radii_table = sol.vdw_scale*pcm.modified_Bondi
    assert original == mossbauer._solvent_label(sol)
    sol.radii_table[8] += .1
    first = mossbauer._solvent_label(sol)
    sol.radii_table[8] += .1
    assert len({original, first, mossbauer._solvent_label(sol)}) == 3
    sol.build()
    sol.radii_table = sol.radii_table.view(np.int64)
    with pytest.raises(ValueError, match='stale'):
        sol._check_point()


def test_invalid_radii():
    sol = water(**check.MATCH).with_solvent
    for invalid in ([2., 2.], [True]*9, np.ones((9, 1))):
        sol.radii_table = invalid
        with pytest.raises(ValueError, match='radii_table'):
            sol.build()
    sol.radii_table = 1.2*pcm.modified_Bondi
    for invalid in (-1., np.nan, np.inf):
        sol.radii_table[8] = invalid
        with pytest.raises(ValueError, match='positive finite'):
            sol.build()


@pytest.mark.parametrize('key,value', [('switch_cutoff', 1.e-8), ('width_table', 'jcp2005')])
def test_widths_part_of_ground_and_td_configuration(key, value):
    ref = water(**check.MATCH).run(conv_tol=1.e-12)
    assert ref.converged
    td = ref.TDA()
    setattr(td.with_solvent, key, value)
    with pytest.raises(ValueError, match='stale'):
        td.kernel()
    td.with_solvent.build()
    with pytest.raises(ValueError, match='same built'):
        td.kernel()
    assert getattr(ref.with_solvent, key) == check.MATCH[key]
    setattr(ref.with_solvent, key, value)
    with pytest.raises(ValueError, match='stale'):
        point.scf_gradient(ref)


@pytest.mark.parametrize('case,options', [
    ('water-hf-s1-opt', dict(optical=True, partitions=True)),
    ('water-pbe0-s1-eq', dict(tda=True, surface='SWIG')),
    ('nh2-uhf-rpa-opt-1', dict(fields='all')),
    ('ch2-pbe0-tda-eq-2', dict(surface='SWIG')),
])
def test_fd_rebuilds_widths_and_switches(case, options):
    common = dict(point=True, fd='direction', level=0, order=11,
                  basis='sto-3g', **check.MATCH, **options)
    if case.startswith('water'):
        result = restricted.benchmark(case, field=True, **common)
    else:
        result = unrestricted.benchmark(case, **common)
    for k, v in check.MATCH.items():
        assert result['cpcm'][k] == v
    rows = result['checks']
    assert len(rows) >= 2
    assert min(row['min_overlap'] for row in rows) > .999
    assert max(abs(row['error']) for row in rows) < 2.e-8
    ground, = [row['ground'] for row in rows if 'ground' in row]
    assert abs(ground['error']) < 2.e-8
    assert len(ground['slopes']) == 2 and len(ground['energies']) == 4


def test_orca_near_sensitive_uhf_root():
    with np.load(utd_cpcm_orca.PROBE_ARCHIVE, allow_pickle=False) as data:
        row = utd_cpcm_orca.compare(data, 'ch2-uhf-rpa-opt-leb-590', point=True, **check.MATCH)
    assert row['points'] == row['orca_points'] == 985
    assert row['errors']['energy'] < 1.1e-9
    assert row['errors']['gradient'] < 2.1e-8
    assert row['errors']['relaxed_mulliken_charges'] < 1.5e-8
